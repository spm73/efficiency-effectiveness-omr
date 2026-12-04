from importlib.metadata import version

_MUSIC21_MAJOR = int(version('music21').split('.')[0])

# format alias: (format supported by music21, extension)
VALID_FORMATS = {
    'musicxml': ('musicxml', '.musicxml'),
}

if _MUSIC21_MAJOR > 9:
    VALID_FORMATS.update(
        {
            'abc': ('abc', '.abc'),
            'kern': ('humdrum', '.krn'),
            'humdrum': ('humdrum', '.krn'),
        }
    )

VALID_TREE_FORMATS = {'musicxml'}
