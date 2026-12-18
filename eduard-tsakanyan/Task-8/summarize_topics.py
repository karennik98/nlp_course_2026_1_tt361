# Lab 8 - Review the recorded inference distributions
# Eduard Tsakanyan, TT361
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parent


def main():
    log = (ROOT / 'inference_results.txt').read_text(encoding='utf-8')
    blocks = log.split('Document: ')[1:]
    print('Recorded dominant topics and probability gaps:')
    for index, block in enumerate(blocks, 1):
        matches = re.findall(r'^(.+?): ([0-9.]+)% \|', block, re.M)
        if len(matches) < 2:
            raise ValueError('Incomplete inference record')
        top, first = matches[0]
        runner, second = matches[1]
        print(f'Text {index}: {top} ({first}%)')
        print(f'  Gap to {runner}: {float(first) - float(second):.2f} percentage points')


if __name__ == '__main__':
    main()
