import cortex


def test_package_exports_core_api():
    assert cortex.__version__ == "0.2.0"
    for name in ("Settings", "Chunk", "LocalIndex", "build_graph", "chunks", "embed"):
        assert hasattr(cortex, name)
