from datetime import datetime, timezone
import hashlib
import os
from typing import Any, Dict, Optional, Tuple, Union
from pydantic import BaseModel, Field, ConfigDict


class Artefact(BaseModel):
    id: str
    name: str
    node_id: str
    content_type: str
    path: str
    version: int = 1
    checksum: str
    timestamp: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    metadata: Dict[str, Any] = Field(default_factory=dict)

    model_config = ConfigDict(frozen=True)


class ArtefactManager(BaseModel):
    storage_dir: str = "./artefacts"
    # Registry to track the latest version of each artefact name
    # Format: {artefact_name: latest_version}
    registry: Dict[str, int] = Field(default_factory=dict)

    model_config = ConfigDict(arbitrary_types_allowed=True)

    def __init__(self, **data: Any):
        super().__init__(**data)
        os.makedirs(self.storage_dir, exist_ok=True)

    def save_artefact(
        self,
        name: str,
        node_id: str,
        content: Union[str, bytes],
        content_type: str,
        metadata: Optional[Dict[str, Any]] = None
    ) -> Artefact:
        """Saves content as a version-controlled file and returns the Artefact metadata."""
        # Determine version
        next_version = self.registry.get(name, 0) + 1
        self.registry[name] = next_version

        # Compute checksum
        if isinstance(content, str):
            content_bytes = content.encode("utf-8")
        else:
            content_bytes = content

        checksum = hashlib.sha256(content_bytes).hexdigest()

        # Build filename with version suffix
        base_name, ext = os.path.splitext(name)
        versioned_filename = f"{base_name}_v{next_version}{ext or '.txt'}"
        file_path = os.path.join(self.storage_dir, versioned_filename)

        # Write content
        mode = "wb" if isinstance(content, bytes) else "w"
        encoding = None if isinstance(content, bytes) else "utf-8"
        with open(file_path, mode, encoding=encoding) as f:
            f.write(content)

        # Create Artefact
        artefact_id = f"art_{checksum[:12]}"
        artefact = Artefact(
            id=artefact_id,
            name=name,
            node_id=node_id,
            content_type=content_type,
            path=file_path,
            version=next_version,
            checksum=checksum,
            metadata=metadata or {}
        )
        return artefact

    def load_artefact(self, name: str, version: Optional[int] = None) -> Tuple[Artefact, Union[str, bytes]]:
        """Loads the content and metadata of a specific version of an artefact.
        
        If version is None, loads the latest version.
        """
        if name not in self.registry:
            raise FileNotFoundError(f"No artefact registered under name '{name}'")

        target_version = version or self.registry[name]
        base_name, ext = os.path.splitext(name)
        versioned_filename = f"{base_name}_v{target_version}{ext or '.txt'}"
        file_path = os.path.join(self.storage_dir, versioned_filename)

        if not os.path.exists(file_path):
            raise FileNotFoundError(f"Artefact file not found: {file_path}")

        # Read content
        with open(file_path, "rb") as f:
            raw_content = f.read()

        # Compute checksum to verify
        checksum = hashlib.sha256(raw_content).hexdigest()

        # Reconstruct the metadata object
        artefact_id = f"art_{checksum[:12]}"
        
        # Read back as string if it is expected to be text
        # Simple heuristic based on common text extensions or content type
        is_binary = ext.lower() in [".png", ".jpg", ".zip", ".tar", ".bin", ".pdf"]
        
        content: Union[str, bytes] = raw_content
        content_type = "application/octet-stream"
        
        if not is_binary:
            try:
                content = raw_content.decode("utf-8")
                content_type = "text/plain"
            except UnicodeDecodeError:
                pass

        artefact = Artefact(
            id=artefact_id,
            name=name,
            node_id="unknown",  # We don't persist node_id mapping globally in registry here
            content_type=content_type,
            path=file_path,
            version=target_version,
            checksum=checksum
        )
        return artefact, content
