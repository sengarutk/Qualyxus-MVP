import asyncio
from pathlib import Path
import logging
import os
import signal
import sys

from src.system.sqlite_recovery import set_aside_if_corrupt
from src.config.vault import ConfigVault
from src.core.factory_manager import FactoryManager
from src.core.hub_connector import HubConnector
from src.logging.event_logger import EventLogger
from src.api.pulse_server import PulseServer
from src.camera.camera_manager import CameraManager
from src.analytics.vlm_narrator import VLMNarrator
from src.fleet.historian import PredictiveHistorian
from src.system.alerts import AlertSender
from src.system.logs import configure as configure_logs
from src.inference.learning import ReviewLearner
from src.operations.jobs import JobQueue, JobWorker
from src.operations.line_control import LineFollower, control_path
from src.operations.mes import MesPusher
from src.operations.reports import ShiftArchiver
from src.system.retention import RetentionWorker
from src.process.service import ProcessIntelligenceService
from src.process.sources import build_cycle_sources

logger = logging.getLogger("QualyxusCore")

class CoreOrchestrator:
    """Starts every part of the runtime, and stops them in an order that loses nothing."""
    def __init__(self):
        self.running = False
        self.t_pulse = None
        
        logger.info("[Main] Bootstrapping Master Lifecycle Orchestrator...")
        self.manager = FactoryManager()
        if not hasattr(self.manager, "register_service"):
            self.manager.register_service = self.manager.register_instance
        self.factory_manager = self.manager
        
        # Hardened Fix: Standardize on explicit single-instance registration syntax
        self.config = ConfigVault.initialize()
        self.manager.register_instance("ConfigVault", self.config)
        
        # Step A: Register the un-mocked VLMNarrator inside the service locator matrix
        self.narrator = VLMNarrator(config=self.config)
        self.manager.register_service("narrator", self.narrator)
        
        # Step B: Register the un-mocked PredictiveHistorian inside the service locator matrix
        self.historian = PredictiveHistorian()
        self.manager.register_instance("PredictiveHistorian", self.historian)
        
        # Persist to the same SQLite/CSV targets the dashboard and analytics read.
        events_db = self.config.get("logging", "sqlite_path", default="data/events/events.db")
        process_db = (self.config.get("process", default={}) or {}).get("db_path", "data/events/process.db")
        for database in (events_db, process_db):
            set_aside_if_corrupt(database)
        self.event_logger = EventLogger(
            sqlite_path=events_db,
            csv_path=self.config.get("logging", "csv_path", default="data/events/events.csv"),
        )
        self.manager.register_instance("EventLogger", self.event_logger)
        
        self.hub_connector = HubConnector(self.config.get("mqtt", default={}) or {})
        self.manager.register_instance("HubConnector", self.hub_connector)
        
        api_cfg = self.config.get("api", default={}) or {}
        self.pulse_server = PulseServer(
            host=str(api_cfg.get("host", "127.0.0.1")),
            port=int(api_cfg.get("port", 8000)), tls_cert=api_cfg.get("tls_cert"), tls_key=api_cfg.get("tls_key"),
            behind_proxy=bool(api_cfg.get("behind_proxy", False)),
        )
        
        # Instantiate Ingestion Plane Layer. CameraManager owns the single batched
        # InferenceMultiplexer that its capture workers submit frames to.
        self.camera_manager = CameraManager(config_data=self.config.raw)
        self.manager.register_instance("CameraManager", self.camera_manager)
        self.multiplexer = self.camera_manager.multiplexer

        # Process-quality intelligence: machine cycles <-> inspected parts.
        self.process_service = None
        process_cfg = self.config.get("process", default={}) or {}
        if process_cfg.get("enabled", False):
            self.process_service = ProcessIntelligenceService(
                process_cfg, cameras_cfg=self.config.get("cameras", default=[]) or [],
            )
            for source in build_cycle_sources(process_cfg):
                self.process_service.attach_source(source)
            self.process_service.add_alert_callback(self._on_process_alert)
            self.manager.register_instance("ProcessIntelligence", self.process_service)
            self.camera_manager.attach_process_service(self.process_service)
        
        self.retention = RetentionWorker(self.config.raw, store=self.process_service.store if self.process_service else None,
                                         event_logger=self.event_logger)

        line = str((self.config.get("process", default={}) or {}).get("line_id") or "Qualyxus")
        self.learner = ReviewLearner(self.config.get("inspection", default={}) or {},
                                     process_service=self.process_service)
        inspection_cfg = self.config.get("inspection", default={}) or {}
        self.line_follower = LineFollower(control_path(self.camera_manager.status_path), self.camera_manager,
                                          teach_dir=inspection_cfg.get("teach_dir", "data/teach"))
        self.camera_manager.line_follower = self.line_follower
        jobs_cfg = self.config.get("jobs", default={}) or {}
        self.jobs = (JobWorker(JobQueue(jobs_cfg.get("dir", "data/jobs")), registry_dir=inspection_cfg.get("registry_dir"),
                               every_s=float(jobs_cfg.get("every_s", 5.0)),
                               gpu_fraction=float(jobs_cfg.get("gpu_fraction", 0.5)),
                               work_dir=jobs_cfg.get("work_dir", "models/anomaly/candidates"))
                     if jobs_cfg.get("enabled", True) else None)
        self.mes = MesPusher(self.config.raw, state_path=Path(self.camera_manager.status_path).with_name("mes.json"))
        self.shift_reports = ShiftArchiver(self.config.raw)
        self.alerts = AlertSender(self.config.get("alerts", default={}) or {}, line, self.camera_manager.health_problems)

        # Centralized lifecycle event to coordinate thread-safe shutdowns
        self.shutdown_trigger_event = asyncio.Event()

    async def start(self):
        """Activates, monitors, and guarantees orderly reclamation of the edge engine processing space."""
        self.running = True
        logger.info("[Main] Qualyxus Edge Engine booting...")
        
        self.factory_manager.boot_singletons()
        
        # Sequential Boot
        logger.info("[Main] Awaiting synchronized bootloader sequences...")
        await self.event_logger.start()
        await self.hub_connector.connect()
        
        # Pass the event loop context down natively
        loop = asyncio.get_running_loop()
        FactoryManager().register_instance("MainEventLoop", loop)
        self._loop = loop
        if self.process_service is not None:
            self.process_service.start()
        await self.camera_manager.start(loop)
        self.retention.start()
        self.alerts.start()
        self.learner.start()
        self.line_follower.start()
        self.mes.start()
        self.shift_reports.start()
        if self.jobs is not None:
            self.jobs.start()
        
        # Spawn background execution daemons
        logger.info("[Main] Spawning background execution daemons...")
        self.t_pulse = asyncio.create_task(self.pulse_server.run_async(), name="PulseServer_Daemon")
        
        logger.info("[Main] Primary edge intelligence pipeline fully engaged.")

        # The API is a convenience: if it dies, inspection keeps running.
        self.t_pulse.add_done_callback(_report_api_end)
        try:
            await self.shutdown_trigger_event.wait()
        except (KeyboardInterrupt, asyncio.CancelledError):
            logger.warning("[Main] Operator interrupt intercepted. Engaging execution barrier bypass.")
            self.shutdown_trigger_event.set()
        finally:
            # Deterministic closure path ensures the teardown matrix fires under all boot/run conditions
            await self.shutdown()

    def _on_process_alert(self, assessment, cycle, prescriptions):
        """High/watch-risk cycle: publish to the plant MQTT uplink and live SSE clients."""
        payload = {
            "type": "process_risk",
            "cycle_id": assessment.cycle_id,
            "machine_id": cycle.machine_id,
            "risk": assessment.risk,
            "decision": assessment.decision,
            "likely_defect": assessment.likely_defect,
            "model_version": assessment.model_version,
            "top_factors": assessment.top_factors,
            "prescriptions": [p.rationale for p in prescriptions],
            "ts": assessment.ts,
        }
        if assessment.decision == "high":
            logger.warning("[Process] HIGH defect risk %.2f on %s (%s)", assessment.risk, assessment.cycle_id,
                           ", ".join(f["feature"] for f in assessment.top_factors[:3]) or "no dominant factor")
        self.event_logger.broadcast_to_subscribers(payload)
        loop = getattr(self, "_loop", None)
        if loop is not None and loop.is_running():
            asyncio.run_coroutine_threadsafe(
                self.hub_connector.bridge.publish_telemetry(f"qualyxus/process/risk/{cycle.machine_id}", payload),
                loop,
            )

    async def shutdown(self):
        if not self.running:
            return
        logger.warning("[Main] Initiating strict 4-stage sequential termination matrix...")
        self.running = False
        
        self.retention.stop()
        self.alerts.stop()
        self.learner.stop()
        self.line_follower.stop()
        self.mes.stop()
        self.shift_reports.stop()
        if self.jobs is not None:
            self.jobs.stop()
        # Stage 1: Halt Ingestion. CameraManager joins the capture workers first (no new frames),
        # then stops the shared inference multiplexer, then drains its disk/reflex writers.
        # It blocks on thread joins, so it runs off the event loop.
        logger.info("[Main] STAGE 1: Halting ingestion loops and freezing data generation...")
        loop = asyncio.get_running_loop()
        await loop.run_in_executor(None, self.camera_manager.stop_all_streams)
        if self.process_service is not None:
            await loop.run_in_executor(None, self.process_service.stop)
        
        # Ask the API server to exit gracefully; cancel it only if it does not comply.
        try:
            await self.pulse_server.stop()
        except Exception as e:
            logger.warning("[Main] Pulse server explicit stop warning: %s", e)
        if self.t_pulse and not self.t_pulse.done():
            try:
                await asyncio.wait_for(asyncio.shield(self.t_pulse), timeout=2.0)
            except (asyncio.TimeoutError, asyncio.CancelledError):
                self.t_pulse.cancel()
                await asyncio.gather(self.t_pulse, return_exceptions=True)
            except Exception as e:
                logger.warning("[Main] Pulse server task ended with error: %s", e)
            
        # Stage 2: leave no advisory flag set on a real PLC
        adapter = self.camera_manager.telemetry.adapter
        if not adapter.is_simulated:
            logger.info("[Main] STAGE 2: Clearing advisory flags on the PLC...")
            await loop.run_in_executor(None, adapter.clear)
        adapter.close()

        # Stage 3: Evacuate Persistence
        logger.info("[Main] STAGE 3: Evacuating persistent logger queues to SQLite/CSV...")
        
        historian = self.factory_manager.get_instance("PredictiveHistorian")
        if historian:
            # Execute blocking thread pool shutdown inside an executor to protect the async event loop
            await loop.run_in_executor(None, historian.close)

        if getattr(self.event_logger, "worker_task", None) and not self.event_logger.worker_task.done():
            self.event_logger.worker_task.cancel()
            await asyncio.gather(self.event_logger.worker_task, return_exceptions=True)
            
        # Stage 4: Sever Network Sockets
        logger.info("[Main] STAGE 4: Closing network connections...")
        await self.hub_connector.disconnect()
        
        self.factory_manager.shutdown_singletons()
        logger.info("[Main] Core shutdown sequence complete. Process exiting cleanly.")

def _report_api_end(task: asyncio.Task) -> None:
    if not task.cancelled() and task.exception() is not None:
        logger.error("[Main] Telemetry API crashed; inspection continues: %s", task.exception())


def _ignore_cancelled_callbacks(loop, context) -> None:
    """The MQTT client's reconnect timer ends in a CancelledError if shutdown catches it waiting."""
    if not isinstance(context.get("exception"), asyncio.CancelledError):
        loop.default_exception_handler(context)


async def main():
    orchestrator = CoreOrchestrator()
    loop = asyncio.get_running_loop()
    loop.set_exception_handler(_ignore_cancelled_callbacks)
    
    def _shutdown_handler():
        logger.warning("[Main] Intercepted OS termination signal. Priming shutdown sequence.")
        orchestrator.shutdown_trigger_event.set()

    # Secure, loop-aware async signal mapping
    for sig in (signal.SIGINT, signal.SIGTERM):
        try:
            loop.add_signal_handler(sig, _shutdown_handler)
        except NotImplementedError:
            pass

    try:
        await orchestrator.start()
    finally:
        logger.info("[Main] Reclaiming OS resources. Process terminating cleanly.")

if __name__ == "__main__":
    os.umask(0o077)      # images, databases and keys are for this account only
    configure_logs()
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        logger.info("[Main] Execution manually interrupted by operator. Halting immediately.")
        sys.exit(0)
