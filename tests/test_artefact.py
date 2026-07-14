import os
import shutil
import pytest
from orchestrator.artefact import ArtefactManager


@pytest.fixture
def art_manager():
    storage = "./test_art_storage"
    if os.path.exists(storage):
        shutil.rmtree(storage)
    manager = ArtefactManager(storage_dir=storage)
    yield manager
    if os.path.exists(storage):
        shutil.rmtree(storage)


def test_artefact_saving_and_versioning(art_manager):
    # Save first version
    art1 = art_manager.save_artefact(
        name="report.txt",
        node_id="node_1",
        content="First report contents.",
        content_type="text/plain",
        metadata={"author": "Alice"}
    )
    
    assert art1.version == 1
    assert art1.name == "report.txt"
    assert os.path.exists(art1.path)
    assert art1.metadata == {"author": "Alice"}
    
    # Save second version
    art2 = art_manager.save_artefact(
        name="report.txt",
        node_id="node_2",
        content="Updated report contents with more data.",
        content_type="text/plain"
    )
    
    assert art2.version == 2
    assert art2.name == "report.txt"
    assert os.path.exists(art2.path)
    assert art2.checksum != art1.checksum
    
    # Load latest version
    meta, content = art_manager.load_artefact("report.txt")
    assert meta.version == 2
    assert content == "Updated report contents with more data."
    
    # Load specific version (version 1)
    meta1, content1 = art_manager.load_artefact("report.txt", version=1)
    assert meta1.version == 1
    assert content1 == "First report contents."
