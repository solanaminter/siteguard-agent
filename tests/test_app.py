import asyncio
from io import BytesIO
from pathlib import Path
from threading import Event

import httpx

from siteguard import app


def test_health_responds_during_analysis(monkeypatch):
    started = Event()
    finish = Event()

    def analyze(file, session, max_frames, stride):
        started.set()
        assert finish.wait(timeout=5)
        return {"frames_processed": 0}

    monkeypatch.setattr(app, "_analyze_video_upload", analyze)

    async def check():
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app.app),
                                     base_url="http://test") as client:
            upload = asyncio.create_task(client.post(
                "/api/analyze/video", files={"file": ("video.mp4", b"video")}))
            try:
                assert await asyncio.to_thread(started.wait, 2)
                health = await asyncio.wait_for(client.get("/health"), timeout=2)
                assert health.status_code == 200
                assert not upload.done()
            finally:
                finish.set()
                assert (await upload).json() == {"frames_processed": 0}

    asyncio.run(check())


def test_video_upload_is_copied_in_chunks_and_removed(monkeypatch):
    content = b"video" * 500_000

    class ChunkedFile(BytesIO):
        def read(self, size=-1):
            assert 0 < size < len(content)
            return super().read(size)

    def analyze(path, session, max_frames, stride):
        path = Path(path)
        assert path.read_bytes() == content
        assert (session, max_frames, stride) == ("cam", 12, 2)
        return path

    monkeypatch.setattr(app, "_analyze_video", analyze)
    path = app._analyze_video_upload(ChunkedFile(content), "cam", 12, 2)
    assert not path.exists()
