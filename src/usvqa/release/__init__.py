"""Build, validate, and load self-contained UTEval dataset releases."""

from .builder import build_release, build_test_release, plan_release, plan_test_release

__all__ = [
    "DEFAULT_RELEASE_ROOT",
    "ReleaseInputCompiler",
    "ReleaseLoader",
    "ReleaseP3Loader",
    "ReleaseP3Materializer",
    "ReleaseFrameStore",
    "TestReleaseInputCompiler",
    "TestReleaseLoader",
    "load_verified_release_manifest",
    "build_release",
    "build_test_release",
    "plan_release",
    "plan_test_release",
]


def __getattr__(name: str):
    if name == "ReleaseP3Materializer":
        from .p3_materializer import ReleaseP3Materializer

        return ReleaseP3Materializer
    if name in {
        "DEFAULT_RELEASE_ROOT",
        "ReleaseInputCompiler",
        "ReleaseLoader",
        "ReleaseP3Loader",
        "ReleaseFrameStore",
        "TestReleaseInputCompiler",
        "TestReleaseLoader",
        "load_verified_release_manifest",
    }:
        from . import runtime

        return getattr(runtime, name)
    raise AttributeError(name)
