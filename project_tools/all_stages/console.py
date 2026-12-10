"""Truthful, dependency-free progress and audited results rendering."""
import math
import sys
import time


_STAGES = ('001', '002', '003')
_TITLES = ('Original configurations', 'RF/XGBoost adjustments', 'Fixed comparison')


class Progress:
    def __init__(self, stream=None, isatty=None, clock=time.monotonic):
        self.stream = stream if stream is not None else sys.stdout
        self.tty = self.stream.isatty() if isatty is None else isatty
        self.clock = clock
        self.completed = 0
        self.current = None
        self.started = None
        self.stopped = False
        self.finished = False
        self.last_render = float('-inf')
        self.frame = 0

    def _write(self, text, transient=False):
        self.stream.write(('\r' if self.tty else '') + text + ('   ' if self.tty and transient else '\n'))
        self.stream.flush()

    def event(self, event):
        kind, stage = event.get('event'), event.get('stage')
        if self.stopped or self.finished:
            raise ValueError('Progress is already closed')
        if kind == 'stage_started':
            if self.current is not None or self.completed == 3 or stage != _STAGES[self.completed]:
                raise ValueError('Unexpected stage start')
            self.current, self.started = stage, self.clock()
            self._write(f'{self.completed}/3 Stage {stage} - {_TITLES[self.completed]} started')
        elif kind == 'stage_completed':
            if self.current != stage or self.current is None:
                raise ValueError('Unexpected stage completion')
            self.completed += 1
            self.current = None
            suffix = ' - closing (awaiting final verification)' if self.completed == 3 else ''
            self._write(f'{self.completed}/3 Stage {stage} audited{suffix}')
        elif kind in ('stage_failed', 'stage_cancelled'):
            if self.current != stage or self.current is None:
                raise ValueError('Unexpected stage failure')
            self.stop()
        else:
            raise ValueError('Unknown progress event')

    def tick(self):
        if not self.tty or self.current is None or self.stopped or self.finished:
            return
        now = self.clock()
        if now - self.last_render < .2:
            return
        self.last_render = now
        spinner = '|/-\\'[self.frame % 4]
        self.frame += 1
        meter = '#' * self.completed + '-' * (3 - self.completed)
        self._write(f'[{meter}] {self.completed}/3 Stage {self.current} - {_TITLES[self.completed]} {spinner} {max(0, now - self.started):.1f}s', transient=True)

    def stop(self):
        if self.finished or self.stopped:
            raise ValueError('Progress is already closed')
        self.stopped = True
        self._write(f'{self.completed}/3 Partial/Stopped')

    def finish_success(self):
        if self.stopped or self.finished or self.current is not None or self.completed != 3:
            raise ValueError('Cannot finish before all stages are audited')
        self.finished = True
        self._write('3/3 Completed')


def format_results(rows, partial=False):
    columns = ('Stage', 'Algorithm', 'CanonicalConfigID', 'DisplayConfigID', 'Recall', 'Precision', 'F1', 'Accuracy')
    formatted = []
    previous = -1
    for row in rows:
        try:
            stage = row['Stage']
            index = _STAGES.index(stage)
            if index < previous:
                raise ValueError('Stages are not ordered')
            previous = index
            values = []
            for key in columns:
                value = row[key]
                if key in columns[4:]:
                    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or not 0 <= value <= 1:
                        raise ValueError(f'Invalid {key}')
                    value = f'{value:.6f}'
                elif not isinstance(value, str) or not value or '\n' in value or '\r' in value:
                    raise ValueError(f'Invalid {key}')
                values.append(value)
            formatted.append(values)
        except (KeyError, TypeError) as error:
            raise ValueError('Missing or invalid result field') from error
    heading = 'PARTIAL - verified rows only; no overall winner' if partial else 'Audited results'
    if not formatted:
        return heading + '\nNo audited rows available.'
    widths = [max(len(name), *(len(row[i]) for row in formatted)) for i, name in enumerate(columns)]
    def line(values):
        return ' | '.join(value.ljust(widths[i]) for i, value in enumerate(values))
    return '\n'.join([heading, line(columns), '-+-'.join('-' * width for width in widths), *(line(row) for row in formatted)])
