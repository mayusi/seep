"""
ONNX Runtime session management.
"""
import onnxruntime as ort
import numpy as np
from pathlib import Path
from typing import Optional, List, Tuple, Dict, Any
import logging
import threading

logger = logging.getLogger(__name__)


class SessionManager:
    """
    Manages ONNX Runtime inference sessions.

    Provides session pooling and GPU memory management.
    """

    def __init__(self, providers: List[Tuple[str, Dict[str, Any]]] = None):
        """
        Initialize session manager.

        Args:
            providers: List of (provider_name, options) tuples
        """
        self.providers = providers or [("CPUExecutionProvider", {})]
        self._sessions: Dict[str, ort.InferenceSession] = {}
        self._lock = threading.Lock()

    def load_session(
        self,
        model_path,
        session_id: str = None
    ) -> Optional[ort.InferenceSession]:
        """
        Load or retrieve an ONNX session.

        Args:
            model_path: Path to ONNX model file (string or Path)
            session_id: Optional session identifier (uses model name if not provided)

        Returns:
            InferenceSession or None if failed
        """
        # Convert string to Path if needed
        if isinstance(model_path, str):
            model_path = Path(model_path)

        if session_id is None:
            session_id = model_path.stem

        with self._lock:
            # Return cached session if exists
            if session_id in self._sessions:
                return self._sessions[session_id]

            # Create new session
            try:
                if not model_path.exists():
                    logger.error(f"Model file not found: {model_path}")
                    return None

                # Session options for optimization
                session_options = ort.SessionOptions()
                session_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

                # Check if using GPU - GPU handles parallelism internally
                provider_names = [
                    p[0] if isinstance(p, tuple) else p
                    for p in self.providers
                ]
                is_gpu = any(
                    'CUDA' in name or 'Tensorrt' in name or 'Dml' in name
                    for name in provider_names
                )

                if is_gpu:
                    # GPU does the work, minimal CPU threads
                    session_options.intra_op_num_threads = 1
                    session_options.inter_op_num_threads = 1
                else:
                    # CPU execution - use available cores
                    import os
                    cpu_count = os.cpu_count() or 4
                    session_options.intra_op_num_threads = cpu_count
                    session_options.inter_op_num_threads = 2

                session_options.execution_mode = ort.ExecutionMode.ORT_PARALLEL

                # DirectML requires mem_pattern disabled, CUDA/CPU can use it
                is_directml = any('Dml' in name for name in provider_names)
                session_options.enable_mem_pattern = not is_directml

                # Build provider list with options and filter by availability
                available = ort.get_available_providers()
                providers = []
                provider_options = []
                for p in self.providers:
                    pname = p[0] if isinstance(p, tuple) else p
                    if pname not in available:
                        continue
                    providers.append(pname)

                    # Get base options
                    base_opts = p[1] if isinstance(p, tuple) else {}

                    # Add DirectML-specific optimizations for RTX 5070
                    if pname == 'DmlExecutionProvider':
                        dml_opts = {
                            'device_id': base_opts.get('device_id', 0),
                        }
                        provider_options.append(dml_opts)
                    else:
                        provider_options.append(base_opts)

                # Fallback to CPU only if nothing matches
                if not providers:
                    providers = ['CPUExecutionProvider']
                    provider_options = [{}]

                # Create session with providers
                session = ort.InferenceSession(
                    str(model_path),
                    sess_options=session_options,
                    providers=providers,
                    provider_options=provider_options
                )

                # Log which provider is actually being used
                actual_providers = session.get_providers()
                logger.info(f"Loaded ONNX session: {session_id} (using: {actual_providers[0] if actual_providers else 'unknown'})")

                # Cache session
                self._sessions[session_id] = session

                return session

            except Exception as e:
                logger.error(f"Failed to load ONNX session: {e}")
                return None

    def get_session(self, session_id: str) -> Optional[ort.InferenceSession]:
        """
        Get a cached session by ID.

        Args:
            session_id: Session identifier

        Returns:
            InferenceSession or None
        """
        with self._lock:
            return self._sessions.get(session_id)

    def run(
        self,
        session_id: str,
        inputs: Dict[str, np.ndarray]
    ) -> Optional[List[np.ndarray]]:
        """
        Run inference on a session.

        Args:
            session_id: Session identifier
            inputs: Dictionary of input name -> array

        Returns:
            List of output arrays or None if failed
        """
        session = self.get_session(session_id)
        if session is None:
            logger.error(f"Session not found: {session_id}")
            return None

        try:
            # Get output names
            output_names = [o.name for o in session.get_outputs()]

            # Run inference
            outputs = session.run(output_names, inputs)
            return outputs

        except Exception as e:
            logger.error(f"Inference failed: {e}")
            return None

    def unload_session(self, session_id: str) -> bool:
        """
        Unload a session to free memory.

        Args:
            session_id: Session identifier

        Returns:
            True if unloaded, False if not found
        """
        with self._lock:
            if session_id in self._sessions:
                del self._sessions[session_id]
                logger.info(f"Unloaded session: {session_id}")
                return True
            return False

    def unload_all(self) -> None:
        """Unload all sessions."""
        with self._lock:
            self._sessions.clear()
            logger.info("Unloaded all sessions")

    def get_input_info(self, session_id: str) -> Optional[List[dict]]:
        """
        Get input information for a session.

        Args:
            session_id: Session identifier

        Returns:
            List of input info dicts or None
        """
        session = self.get_session(session_id)
        if session is None:
            return None

        inputs = []
        for input_node in session.get_inputs():
            inputs.append({
                'name': input_node.name,
                'shape': input_node.shape,
                'type': input_node.type
            })
        return inputs

    def get_output_info(self, session_id: str) -> Optional[List[dict]]:
        """
        Get output information for a session.

        Args:
            session_id: Session identifier

        Returns:
            List of output info dicts or None
        """
        session = self.get_session(session_id)
        if session is None:
            return None

        outputs = []
        for output_node in session.get_outputs():
            outputs.append({
                'name': output_node.name,
                'shape': output_node.shape,
                'type': output_node.type
            })
        return outputs

    @property
    def loaded_sessions(self) -> List[str]:
        """Get list of loaded session IDs."""
        with self._lock:
            return list(self._sessions.keys())
