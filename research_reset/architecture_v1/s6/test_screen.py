"""Small synthetic regressions; no external access."""
from research_reset.prep.net import RangeFile


def test_adjacent_zip_members_across_partial_block():
    class Local:
        blob = bytes(range(30))

        def size_of(self, url):
            return len(self.blob)

        def get_range(self, url, start, end):
            return self.blob[start:end]

    fp = RangeFile(Local(), 'test')
    fp.BLOCK = 8
    assert fp.read(13) == Local.blob[:13]
    assert len(fp._cache[1]) == 8
    assert fp.read(12) == Local.blob[13:25]
    fp.seek(14)
    assert fp.read() == Local.blob[14:]
