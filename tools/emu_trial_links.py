"""Print the three localhost EMU task links for one participant code."""

import argparse
import re
from urllib.parse import urlencode

from level_generation.generating_levels_interleaved import EMU_SET_NAMES


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('participant_code')
    args = parser.parse_args()
    if not re.fullmatch(r'[A-Za-z0-9_-]+', args.participant_code):
        parser.error('participant code must contain only letters, digits, hyphens, or underscores')

    for label, experiment in EMU_SET_NAMES.items():
        query = urlencode({
            'participantId': args.participant_code,
            'params_name': 'emu_research_params',
            'experiment': experiment,
        })
        print(f'Set {label}  http://localhost:8000/?{query}')


if __name__ == '__main__':
    main()
