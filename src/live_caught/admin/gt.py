"""Ground truth file access."""
import json
import re
from pathlib import Path
from .catalog_ops import AdminError, Catalog, LOCK, atomic_write, check

class GroundTruth:
    def __init__(self, root):
        self.root = Path(root)
        self.directory = self.root / 'eval/live_sing_range'

    def path(self, video_id):
        if not re.fullmatch(r'[A-Za-z0-9_-]+', video_id):
            raise AdminError(400, {'error': 'Invalid video_id'})
        return self.directory / (video_id + '.json')

    def list(self):
        files = [json.loads(p.read_text(encoding='utf-8')) for p in sorted(self.directory.glob('*.json'))]
        return [f for f in files if 'ranges' in f]

    def media(self, video_id):
        """Local picture + sound (scripts/fetch_vod_video.sh), or the sound alone until that exists."""
        stem = self.path(video_id).stem
        for suffix in ('.mp4', '.opus'):
            path = self.root / 'data/demo_vods' / (stem + suffix)
            if path.is_file():
                return path
        raise AdminError(404, {'error': 'No local media for ' + video_id})

    def wave(self, video_id):
        """Loudness of the evaluated audio, one byte per 20 ms (full scale = 99.5th percentile)."""
        import numpy as np
        path = self.root / 'data/demo_vods' / (self.path(video_id).stem + '.16k.f32.npy')
        if not path.is_file():
            raise AdminError(404, {'error': 'No decoded audio for ' + video_id})
        pcm, hop = np.load(path, mmap_mode='r'), 320
        n = len(pcm) // hop
        rms = np.concatenate([np.sqrt(np.mean(np.square(pcm[i * hop:min(i + 50_000, n) * hop].reshape(-1, hop)), axis=1))
                              for i in range(0, n, 50_000)])
        return (np.clip(rms / max(float(np.percentile(rms, 99.5)), 1e-9), 0, 1) * 255).astype(np.uint8).tobytes()

    def get(self, video_id):
        path = self.path(video_id)
        if not path.is_file():
            raise AdminError(404, {'error': 'Ground truth not found'})
        return json.loads(path.read_text(encoding='utf-8'))

    def put(self, video_id, data):
        path = self.path(video_id)
        if not isinstance(data, dict) or data.get('video_id') != video_id or data.get('format') != 'live_sing_range/1' or data.get('status') not in ('draft', 'confirmed'):
            raise AdminError(400, {'errors': ['Expected matching video_id, live_sing_range/1 format and draft/confirmed status']})
        with LOCK:
            records = Catalog(self.root).records()
            check(*records)
            errors, last = [], 0.0
            known = {w['id'] for w in records[0]} | {'Unknown Song', 'Not Singing'}
            for i, r in enumerate(data.get('ranges') or [], 1):
                if not r['start'] < r['end'] or r['start'] < last - 1e-6:
                    errors.append(f'range {i}: empty, reversed or overlapping the one before')
                if r['label'] not in known:
                    errors.append(f'range {i}: unknown label {r["label"]}')
                last = r['end']
            if errors or not data.get('ranges'):
                raise AdminError(400, {'errors': errors or ['No ranges']})
            atomic_write(path, json.dumps(data, ensure_ascii=False, indent=1) + '\n')
        return data
