'''
# Replicable detection of nucleation events in titration data


Run with:
    python3.13 app.py

Developed using:
    python3.13
    numpy==2.3.2
    matplotlib==3.10.5
    scipy==1.16.1
    panel==1.7.5

Code structure:
    Code is complete in this one file.
    Uses panel components stored in BODY.
    These components are populated by the return of functions that structure
    the implemented functionality.
    Starts with 'WorkSteps' in a linked list that store the measurement data as
    a 'Table', last workstep is parent to all 'Detection' Nodes which store the
    detection results.
'''

import time

t_init = time.time()

from typing import Callable, Self, Any
from types import NoneType, MethodType

from dataclasses import dataclass

from bokeh.models.formatters import BasicTickFormatter
from bokeh.resources import INLINE
from contextlib import ExitStack
from datetime import datetime
from io import BytesIO
import logging
import numpy as np
import matplotlib as mpl
from matplotlib.figure import Figure
import panel as pn
import param
from param.parameterized import batch_call_watchers
from pathlib import Path
from scipy.ndimage import median_filter, gaussian_filter, maximum_filter1d, uniform_filter1d
from scipy.signal import savgol_filter


DEBUG = False
DEVEL = False

log = logging.getLogger(__name__)
log.setLevel(logging.DEBUG if DEBUG else logging.INFO)
if DEBUG:
    logformat = '%(asctime)s [%(levelname).1s] %(module)s:%(funcName)s:%(lineno)d: %(message)s'
else:
    logformat = '%(asctime)s [%(levelname).1s] : %(message)s'

log.parent.handlers[0].setFormatter(logging.Formatter(logformat))


class PatchFilter(logging.Filter):
    msg = 'Dropping a patch because it contains a previously known reference'

    def filter(self, record):
        return not record.getMessage().startswith(self.msg)


log.parent.handlers[0].addFilter(PatchFilter())


mpl.use("svg")

pn.extension('mathjax', defer_load=True, loading_indicator=True)

raw_css = ["""
         .blue-box {
             background-color: #aaffff;
             padding: 10px;
             border-radius: 5px;
             border: 2px solid #0000ff;
             }
         .red-box {
             background-color: #ffaaff;
             padding: 10px;
             border-radius: 5px;
             border: 2px solid #ff0000;
             }
         """]


class Table(np.ndarray):
    ''' Numpy array that has string labeled axes. '''
    def __new__(cls, a, labels=None, dtype=None, order=None, *, copy=None, like=None):
        obj = np.asarray(a, dtype=dtype, order=order, copy=copy, like=like).view(cls)

        if labels is None:
            obj.labels = tuple(None for _ in range(obj.ndim))
        elif (isinstance(labels, (list, tuple))
              and all(isinstance(i, str) for i in labels)):
            obj.labels = (tuple(labels), *(None for _ in range(obj.ndim - 1)))
        elif (isinstance(labels, (list, tuple))
              and all(isinstance(i, (NoneType, list, tuple)) for i in labels)
              and all(isinstance(i, str) for ii in labels if ii is not None for i in ii)):
            obj.labels = (
                    *(tuple(i) if i is not None else None for i in labels),
                    *(None for _ in range(obj.ndim - len(labels)))
                    )
        else:
            raise ValueError(f'cannot handle labels: {labels}')

        assert (all(len(i) == j for i, j in zip(obj.labels, obj.shape) if i is not None))

        obj._idxs = tuple({l: i for i, l in enumerate(lbls)}
                          if lbls is not None else None
                          for lbls in obj.labels)

        assert (all(len(i) == len(j) if i is not None and j is not None else (i is None and j is None) for i, j in zip(obj.labels, obj._idxs)))
        return obj

    def __array_finalize__(self, obj):
        if obj is None:
            return
        self.labels = getattr(obj, "labels", tuple(None for _ in obj.shape))
        self._idxs = getattr(obj, "_idxs", tuple(None for _ in obj.shape))
        assert (isinstance(self.labels, tuple))

    def __getitem__(self, key):
        key = self._key_parser(key)
        return super().__getitem__(key).view(np.ndarray)

    def __setitem__(self, key, value, /):
        key = self._key_parser(key)
        return super().__setitem__(key, value)

    def _key_parser(self, index, axis=None, *, top=True):
        if isinstance(index, str):
            # arr['lblx']
            if axis is None:
                axis = 0
            return self._idxs[axis][index]
        if isinstance(index, list):
            # arr[['lblx1, 'lblx2']]
            return [self._key_parser(i, axis, top=False) for i in index]
        if isinstance(index, tuple):
            # arr[('lblx1, 'lbly1')]
            if top:
                return tuple([self._key_parser(idx, i, top=False) for i, idx in enumerate(index)])
            else:
                return tuple([self._key_parser(idx, top=False) for idx in index])
        else:
            return index


def norm1(x: np.ndarray, axis=None) -> np.ndarray:
    ''' normalize data between 0 and 1 '''
    rng = np.asarray(x.max(axis=axis, keepdims=True) - x.min(axis=axis, keepdims=True))
    rng = np.where(rng == 0, 1, rng)
    return (x - x.min(axis=axis, keepdims=True)) / rng


def stdnorm(x: np.ndarray, axis=None) -> np.ndarray:
    ''' normalize data so mu=0 and +/-sigma = 1 '''
    std = x.std(axis=axis, ddof=1, keepdims=True)
    std[std <= 0.0] = np.inf
    return (x - x.mean(axis=axis, keepdims=True)) / std


def derive(y, x=None, k=1):
    ''' k-th derivative of y, using optional x axis '''
    if x is None:
        x = np.arange(len(y))
    out = y.copy()
    for i in range(k):
        out = np.gradient(out, x)
    return out


def chebychev(sigmas: np.ndarray) -> np.ndarray:
    ''' chebychev apx of probability: P(|x - mu| >= k*sigma) = 1/k**2 '''
    out = sigmas**2
    out[out <= 1] = 1
    return 1 / out


# Do not use scipy.stats linreg because mine seems to be 50% faster in practice.
def linreg(x, y) -> tuple[float, float]:
    ''' fit y = m * x + c  returns (m,c) '''
    xmn, ymn = x.mean(), y.mean()

    xxsd = np.sum((x - xmn)**2)
    xysd = np.sum((x - xmn) * (y - ymn))

    m = xysd / xxsd
    c = ymn - m * xmn
    return m, c


class WorkStep(param.Parameterized):
    ''' Operation in chain that modifies the data or sets a auxiliary value '''
    parent: Self | None = param.Parameter(allow_None=True, default=None)
    caption: str
    value: Table | None = param.Parameter(allow_None=True, default=None)
    aux: dict = param.Dict(default={})

    def stringify(self) -> str:
        return f'{self.caption}\n' + '\n'.join(
                f'\t{k}: {v}'
                for k,v in self.aux.items() if not k.startswith('_')
                )

    # abstract function that returns identity. should not be called
    def work(self, *_):
        return None if self.parent is None else self.parent.value

    def retrieve_aux(self, key) -> Any | None:
        try:
            log.debug(f'retrieve aux: {str(self.aux[key])[:80]}')
            return self.aux[key]
        except KeyError:
            pass
        if self.parent is None:
            raise KeyError(f"aux value for '{key}' not in this '{self.__class__.__name__}'-chain")
        return self.parent.retrieve_aux(key)

    def view(self, data: Table | None, kind='standard', legend=True) -> pn.pane.Matplotlib | pn.pane.Markdown:
        ''' plot workstep data of kind: {'standard', 'deriv2', xExtremaFocus'} '''
        log.debug(f'try to plot the values: {data}')
        if data is None:
            return pn.pane.Markdown('No data loaded.')
        log.info(f'plot data with labels: {data.labels}')

        lbl_x: str = '[index]'
        x = np.arange(data.shape[1])
        try:
            lbl_x = self.retrieve_aux('x')[0]
            assert (lbl_x in data.labels[0])
            x = data[lbl_x]
        except KeyError as e:
            log.warn('cannot deduce x axis, use index for view')
            log.debug(e, exc_info=True)

        lbl_ys: list[str] = []
        try:
            lbl_ys = self.retrieve_aux('ys')
            assert (all(i in data.labels[0] for i in lbl_ys))
            ys = data[lbl_ys]
        except KeyError as e:
            log.warn('cannot deduce y axis, use all except x for view')
            log.debug(e, exc_info=True)
            lbl_ys = [i for i in data.labels[0] if i not in lbl_x]
            ys = data[lbl_ys]

        log.debug(f'{lbl_x=}, {lbl_ys=}, {x.shape=}, {ys.shape=}')

        if ys.shape[0] == 0:
            return pn.pane.Markdown('No sensible selection: no ys')
        elif ys.size == 0:
            return pn.pane.Markdown('No sensible selection: no data left')

        fcts: list[Callable] = {
                'standard': [(lambda v:v, lambda v:v), (lambda v:v, norm1)],
                'deriv2': [(lambda v:v, norm1),
                           (lambda v:v, lambda v:norm1(derive(v,x))),
                           (lambda v:v, lambda v:norm1(derive(v,x,2)))],
                'xExtremaFocus': [(lambda v:v[:len(v)//10+1], lambda v:norm1(v[:len(v)//10+1])),
                                  (lambda v:v, norm1),
                                  (lambda v:v[-len(v)//10-1:], lambda v:norm1(v[-len(v)//10-1:]))]
                }[kind]

        fig = Figure()
        fig.clear()
        try:
            fig.suptitle(self.retrieve_aux('filename'))
        except KeyError:
            pass
        axes = fig.subplots(ncols=len(fcts))
        w, h = fig.get_size_inches()
        fig.set_size_inches(w * len(fcts), h * 1)
        for ax, (fx, fy) in zip(axes, fcts):
            for l in lbl_ys:
                ax.plot(fx(x), fy(data[l]), label=l, alpha=0.6)
            ax.set_xlabel(lbl_x)
        if legend:
            axes[0].legend(loc='upper right', framealpha=0.2)

        log.debug(f'{fig.dpi=}, {fig.get_size_inches()=}')
        w, h = fig.get_size_inches()
        out = pn.pane.Matplotlib(fig, format='svg', tight=True, height=240)
        out.styles = {'margin': '0 auto'}
        return out


if DEVEL:
    t_start = time.time()

BODY = pn.WidgetBox()

header = pn.pane.Markdown(r'''
# Reproducible Nucleation Event Detection

This program loads data from a titration experiment for multiple detectors
and detects events in a reproducible manner.

Reproducible means that given the exact same input,
all outputs will be the same.
''', stylesheets=raw_css)

BODY.append(header)


RAWDATA: WorkStep = WorkStep()


def load_data(ws: WorkStep) -> pn.viewable.Viewable:
    ws.caption = 'Load Data'
    text = pn.pane.Markdown(r'''
## Load Data
A dataset is assumed be a columnwise csv file (default ',' as delimiter)
with labels in the first row.
''', stylesheets=raw_css)

    ui_file = pn.widgets.FileInput(accept='.csv')
    opts = {i:i for i in [',',';','.',':']} | {'<Space>':' ', '<Newline>':'\n'}
    ui_del = pn.widgets.Select(name='Delimiter', options=opts)

    ws.aux['_filecontent'] = ui_file.value
    ws.aux['filename'] = ui_file.filename
    ws.aux['delimiter'] = ui_del.value

    ui = pn.Row(ui_file, ui_del)

    def fileparse(self, content, fn, delimiter):
        assert (len(self.aux.keys()) == 3)
        if content is None:
            log.debug(f"No datafile specified, delimiter: '{delimiter}'")
            with batch_call_watchers(self):
                self.param.update({
                    'aux': self.aux | {
                        '_filecontent': content,
                        'filename': fn,
                        'delimiter': delimiter},
                    'value': None,
                    })
                return

        try:
            log.info(f"try to load file '{fn}', delimiter: '{delimiter}'")
            log.debug(f"content: {[content[:320], '...', content[-80:]] if content else content}")
            buf = BytesIO(content)
            labels = [s.strip()
                      for s in buf.readline().decode().split(delimiter)
                      ]
            log.debug(f"{labels=}")

            # make array column wise mem layout, do  mostly column access.
            val = Table(np.genfromtxt(buf,
                                      delimiter=delimiter,
                                      dtype=float,
                                      encoding=None).T.copy(order='C'),
                        labels=labels)
            log.info(f"Loaded data of shape {val.shape} from '{fn}'")
        except Exception as e:
            val = None
            log.warning("Cannot load data, bad format?")
            log.debug(e, exc_info=True)

        with batch_call_watchers(self):
            self.param.update({
                'aux': self.aux | {
                    '_filecontent': content,
                    'filename': fn,
                    'delimiter': delimiter},
                'value': val,
                })
            return

    ws.work = MethodType(fileparse, ws)
    bnd_work = pn.bind(ws.work, ui_file, ui_file.param.filename, ui_del, watch=True)

    if DEVEL:
        import os
        with open(os.path.join(os.getcwd(), 'data', 'example.csv'), 'rb') as f:
            ui_file.param.update(filename='example.csv', value=f.read())

    return pn.WidgetBox(text, ui, pn.bind(ws.view, ws.param.value))


BODY.append(load_data(RAWDATA))


TRACESEL: WorkStep = WorkStep(parent=RAWDATA)


def select_trace(ws: WorkStep) -> pn.viewable.Viewable:
    assert (ws.parent is not None)
    assert (id(ws.parent.aux) != id(ws.aux))

    ws.caption = 'Trace selection'
    text = pn.pane.Markdown(r'''
## Trace selection

Specify the x axis (defaults to first column) and y axes.

<div class='red-box'>
<span style="color:DarkRed">

Including the x axis in the 'ys' makes no sense.
<br>
Further, it might have strange effects on the data in later steps.
<br>
If it is selected by accident, it should be unselected to reverse the effects.
</span>
</div>
''', stylesheets=raw_css)

    ws.aux['x'] = []
    ws.aux['ys'] = []
    ws.aux['xstep'] = 0.0

    ui_x = pn.widgets.MultiSelect(name='x', size=4)
    ui_ys = pn.widgets.MultiSelect(name='ys', size=4)

    def singleselect(event):
        log.debug(f'x sel: {event}')
        if len(event.new) > 1:
            ui_x.value = [event.new[-1]]

    ui_x.param.watch(singleselect, 'value')

    ui = pn.Row(ui_x, ui_ys)

    def setup_ui_tracesel(data: Table | None):
        opts = []
        if data is not None and data.labels[0] is not None:
            opts = list(data.labels[0])
        xval = [i for i in ui_x.value if i in opts]
        if not xval and opts:
            xval = opts[0:1]

        with (batch_call_watchers(ui_x), batch_call_watchers(ui_ys)):
            ui_x.param.update({
                'options': opts,
                'size': max(len(opts), 4),
                'value': xval
                })
            ui_ys.param.update({
                'options': opts,
                'size': max(len(opts), 4),
                'value': [i for i in ui_ys.value if i in opts]
                })

            log.info(f'set trace selection options: {ui_ys.options}, x: {ui_x.value}, ys: {ui_ys.value}')
            return

    bnd_traceui = pn.bind(setup_ui_tracesel, ws.parent.param.value, watch=True)

    def trac_sel(self: WorkStep, parent: Table | None, x: list[str], ys: list[str]):
        if parent is None or parent.labels[0] is None:
            log.debug('cannot select traces, no parent.')
            parlabels = []
        else:
            parlabels = parent.labels[0]

        labels = [i for i in parlabels if i in x or i in ys]
        if not labels:
            log.debug('no labels found, do not set.')
            with batch_call_watchers(self):
                self.param.update({
                    'aux': self.aux | {
                        'x': [],
                        'ys': [],
                        'xstep': 0.0
                        },
                    'value': None,
                    })
            return

        out = Table(parent[labels].copy(), labels)

        # TODO: handle what happens when not all x are unique: take average and
        #       condense.
        #       AND issue a notification text?

        log.info(f"select labels: {x=}, {ys=} to shape '{out.shape}'")
        if x and (out[x][1:] <= out[x][:-1]).any():
            log.warn(f"label {x=} is not strictly increasing, might be bad")

        if x and len(out[x].flatten()) >= 2:
            xstep = np.gradient(out[x].flatten()).mean()
        else:
            xstep = 0.0

        with batch_call_watchers(self):
            self.param.update({
                'aux': self.aux | {
                    'x': [i for i in x],
                    'ys': [i for i in ys],
                    'xstep': xstep
                    },
                'value': out,
                })
            return

    ws.work = MethodType(trac_sel, ws)
    bnd_work = pn.bind(ws.work, ws.parent.param.value, ui_x, ui_ys, watch=True)

    if DEVEL:
        bnd_traceui()  # DEVEL loads data before, so do manual.
        with (batch_call_watchers(ui_x), batch_call_watchers(ui_ys)):
            ui_x.value = ['Time [s]']
            ui_ys.value = ['pH', 'Ca-Potential [mV]', 'Conductivity [mS/cm]', 'Transmittance [mV]', 'n(free Ca) [mmol]']

    return pn.WidgetBox(text, ui, pn.bind(ws.view, ws.param.value))


BODY.append(select_trace(TRACESEL))

CROPPED = WorkStep(parent=TRACESEL)


def crop(ws: WorkStep) -> pn.viewable.Viewable:
    assert (ws.parent is not None)
    assert (id(ws.parent.aux) != id(ws.aux))

    ws.caption = 'Data cleanup: Cropping'
    text = pn.pane.Markdown(r'''
## Data cleanup: Cropping

Data at the start and at the end which is not meaningful can be cropped off.

For example, if the actual experiment starts after the measurement was started
or measurements were collected while the system was assembled or disassembled.

* Remove data in the beginning where any sensor shows 'pre-equilibrium' behaviour.
* Maybe remove excessive measurement data at the end which is not of interest.

<div class='blue-box'>
<span style="color:DarkBlue">

* For good measure, usually the first few data points can be safely discarded.
* There is no need to be pedantic about this: It is either obivous where to crop
  and likely no need for high precission.
</span>
</div>

<div class='red-box'>
<span style="color:DarkRed">

Do not excessively remove from the beginning of the measurement.
<br>
Methods need sufficient data which represents readings before the event.
</span>
</div>
''', stylesheets=raw_css)

    ui = pn.widgets.slider.EditableRangeSlider(name='Crop Range')

    def setup_ui_crop(data: Table | None):
        if data is None:
            log.debug('cannot setup crop ui, no parent.')
            return

        try:
            lbl_x = ws.retrieve_aux('x')
            log.debug(f"{ws.parent.retrieve_aux('x')=}, {data.labels=}, {ws.aux=}, {ws.parent.aux=}")
            log.debug(f"{lbl_x=}, {data.labels=}, {ws.aux=}, {ws.parent.aux=}")
            if not lbl_x:
                raise KeyError
            log.debug(f"{data[lbl_x]=}")
            x = data[lbl_x]
        except KeyError:
            lbl_x = ['[index]']
            x = np.arange(data.shape[1])
        log.info(f"use axis '{lbl_x}' for crop selection from {x.min()} to {x.max()}")

        log.debug(f'initial {ui.value=}, {ui.start=}, {ui.end=}')
        if ui.value[0] <= ui.start and ui.end <= ui.value[1]:
            # currently maxrange, so keep in new data.
            s, e = x.min(), x.max()
            val = (s, e)
        else:
            s, e = x.min(), x.max()
            val = (max(min(ui.value[0], e), s), min(max(ui.value[1], s), e))
        log.debug(f'initial {val=}, {s=}, {e=}')
        with batch_call_watchers(ui):
            ui.fixed_start, ui.fixed_end = None, None
            try:
                ui.param.update({
                    'name': f"Crop Range [{lbl_x[0]}]",
                    'start': s,
                    'end': e,
                    'fixed_start': s,
                    'fixed_end': e,
                    'value': tuple(max(min(i, e), s) for i in val),
                    })
            except ValueError:
                log.info(f'exception happened, probably because of unhandled race in library')
            log.debug(f'final {ui.value=}, {ui.start=}, {ui.end=}')
            return

    bnd_ui = pn.bind(setup_ui_crop, ws.parent.param.value, watch=True)

    ws.aux['croprange'] = (0, 0)
    ws.aux['_croprange_idx'] = (0, 0)

    def cropping(self, data: Table | None, rng: tuple):
        if data is None:
            log.debug('cannot crop, no parent.')
            with batch_call_watchers(self):
                self.param.update({
                    'aux': self.aux | {
                        'croprange': (0, 0),
                        '_croprange_idx': (0, 0)
                        },
                    'value': None,
                    })
                return

        try:
            lbl_x = self.retrieve_aux('x')
            if lbl_x is None:
                raise KeyError
            lbl_x = lbl_x[0]
            x = data[lbl_x]
        except KeyError:
            lbl_x = '[index]'
            x = np.arange(data.shape[1])
        log.info(f"do cropping on axis '{lbl_x}' ({x.min()} - {x.max()}) to {rng}.")

        start = np.argmax(x >= rng[0])
        end = len(x) - np.argmax(x[::-1] <= rng[1]) - 1
        log.debug(f"{x[start]=}, {x[end]=}")

        log.debug(f"'{lbl_x}' {rng} -> idx {start}:{end}.")
        out = Table(
                data[:, slice(start, end+1)].copy(),
                labels=[i for i in data.labels]
                )
        log.debug(f"crop {data.shape} to {out.shape}")

        xstep = 0.0
        if len(x[start:end+1]) >= 2:
            xstep = np.gradient(x[start:end+1]).mean()

        with batch_call_watchers(self):
            self.param.update({
                'aux': self.aux | {
                    'croprange': rng,
                    '_croprange_idx': (int(start), int(end)),
                    'xstep': xstep,
                    },
                'value': out,
                })
            return

    ws.work = MethodType(cropping, ws)
    bnd_work = pn.bind(ws.work, ws.parent.param.value, ui, watch=True)

    if DEVEL:
        bnd_ui()
        ui.value = (2000, 30000)

    return pn.WidgetBox(text, ui, pn.bind(ws.view, ws.param.value, kind='xExtremaFocus', legend=False))


BODY.append(crop(CROPPED))


FILTERED = WorkStep(parent=CROPPED)

# TODO: in here seems to be the reason for the bokeh warning
#       "[W] document:apply_json_patch:377: Dropping a patch because it contains a previously known reference (id='p1234'). Most of the time this is harmless and usually a result of updating a model on one side of a communications channel while it was being removed on the other end."
#       most probably in the reinitialization of the grid.
# NOTE: Keeping references to widgets does not solve this.
def filtering(ws: WorkStep) -> pn.viewable.Viewable:
    assert (ws.parent is not None)

    ws.caption = 'Data Cleanup: Filtering'
    text = pn.pane.Markdown(r'''
## Data cleanup: Filtering

Sometimes sensor readings are faulty.
This can be remedied by the application of filters.


The filters employed here are:

* **Median**: Strong rejection of outliers. Potentially introduces steps into
  the data.
* **Gaussian**: Smoothing filter that assumes values close to another are
  similar. Smears out features.
* **Savitzky-Golay**: Smoothing filter good at preserving features assuming
  there is a higher order correlation in the data. Might hallucinate features and
  oscillations into noisy or suddenly changing data.

<div class="red-box">
<span style="color:DarkRed">

Due to artifacts, data in the beginning and the end will be ignored based on the
filter widths.
<br>
Removes half width of maximum filter.
</span>
</div>

<div class="red-box">
<span style="color:DarkRed">

This step is in interplay with the actual detection.
<br>
Reckless application filters might corrupt the results.
<br>
Some back and forth for gaining experience might be required.
<br>
As a rule of thumb:
The detected events are smeared proportional to the traces filter width.
</span>
</div>

<div class="blue-box">
<span style="color:DarkBlue">

In general: Modification as small as possible, just as much which is required
to show the real trend in the noisy data.

* Median: Width so the width of a freak event is not the majority contribution
to the filter width. i.e.: Assume maximum 2 point wide freak data -> 5pt width.

* Gaussian: Filter removes random noise as efficient as possible without
smearing to much. In the order of the expected feature occurance speed.

* Savitzky-Golay: Window similar to the gaussian filter, but can be selected
  broader. Order of the filter as low as possible and much lower than the window
  width. i.e. Order of 3 for 15 data points window.
  *Assume there is little reason for excessively high orders;
  rather reduce the order and the window width.*

**When processing multiple similar datasets after another, it makes sense to
keep each specific traces filter values the same for comparability.**

*There is the option to determine the values heuristically.
<br>
Heuristic means a set of rules that likely produce resonable desired results (here: maximum filter effect with minimum filter width while avoiding negative effects),
but might fail severely.*
</span>
</div>
''', stylesheets=raw_css)

    ws.aux['filters_idx'] = {}

    mode = 'nearest'
    FLTFCT = [
            lambda x, md: median_filter(x, md, mode=mode),
            lambda x, gs: gaussian_filter(x, gs/3, mode=mode),
            lambda x, sgw, sgo: savgol_filter(x, sgw, sgo, mode=mode),
            ]

    class FilterGrid(pn.viewable.Viewer):
        FIELDS = ["Median win", r"Gauss win ($$3\sigma$$)", "SavGol win", "SavGol ord"]
        DEFAULT = [7, 31, 91, 3]
        assert (len(FIELDS) == len(DEFAULT))

        HEADER = (
                [pn.pane.Markdown('**Filter width in index points**')]
                + [pn.pane.Markdown(f) for f in FIELDS]
        )

        filters = param.Dict()
        _trigger = param.Event()

        _grid: pn.GridBox
        _filter_widgets: dict
        _valwatchers: dict

        def __init__(self, **params):
            super().__init__(**params)
            self._grid = pn.GridBox(ncols=len(self.FIELDS) + 1)
            assert (self._grid.ncols == len(self.HEADER))
            self._valwatchers = {}
            self.filters = {}
            self._filter_widgets = {}

            self.param.watch(lambda _: self._update_filters(), '_trigger')

        def _update_filters(self):
            crude = [
                    w.value if isinstance(w, pn.widgets.IntInput) else w.object
                    for w in self._grid[self._grid.ncols:]
                    ]
            log.debug(f'update filters: {crude}')
            out: dict = {}
            k = ''
            for v in crude:
                if isinstance(v, int):
                    out[k].append(v)
                else:
                    k = v
                    out[k] = []

            assert('' not in out.keys())

            # only update if old is not same as new.
            # test for differing traces
            if not (
                    len(self.filters.keys())
                    == len(out.keys())
                    == len(set(out.keys()).intersection(self.filters.keys()))
                    ):
                log.info('set new filters')
                self.filters = out
                return

            # test for same traces, differing values
            for k,vs in out.items():
                try:
                    old = self.filters[k]
                    if (len(old) != len(vs)
                        or any(i != j for i,j in zip(vs, old))):
                        log.info('set new filters')
                        self.filters = out
                        return
                except KeyError:
                    log.info('set new filters')
                    self.filters = out
                    return

            log.debug('kept filter settings same')
            return

        def __panel__(self):
            return self._grid

        def clear(self):
            log.debug(f'clear grid')
            with batch_call_watchers(self):
                self._grid.clear()
                self.filters = {}
                return

        @pn.io.hold()
        def setup(self, labels: list, default: list | None = None, end = 100):
            if default is None:
                default = self.DEFAULT
            if not labels:
                self.clear()
            assert (len(self.FIELDS) == len(default))

            out = []
            out.extend(self.HEADER)
            for ly in labels:
                if ly in self._filter_widgets.keys():
                    line = self._filter_widgets[ly]
                    for w in line[1:]:
                        w.param.update({
                            'value': min(max(w.start, w.value), end),
                            'end': end,
                            })
                    log.info(f"reuse stored filter values for '{ly}': {line[1:]}")
                else:
                    line = [pn.pane.Str(ly)] + [
                            pn.widgets.IntInput(start=1, end=end, width=100)
                            for _ in self.FIELDS
                            ]
                    for f,wdg,v in zip(self.FIELDS, line[1:], self.DEFAULT):
                        if f == 'SavGol ord':
                            wdg.start = 0
                            wdg.end = line[-2].value - 1

                            def ordcor(event, wdg=wdg):
                                log.debug(f'{wdg.end=} -> {event.new=}')
                                newend = max(wdg.start, event.new-1)
                                wdg.param.update({
                                    'end': newend,
                                    'value': max(min(newend, wdg.value), wdg.start),
                                    })

                            line[-2].param.watch(ordcor, 'value')
                        wdg.value = max(min(v, wdg.end), wdg.start)
                        self._valwatchers[wdg] = wdg.param.watch(
                                lambda _: self.param.trigger('_trigger'),
                                'value', queued=True, precedence=10
                                )


                    self._filter_widgets[ly] = line
                out.extend(line)

            with batch_call_watchers(self):
                self.clear()
                self._grid.extend(out)
                if out[self._grid.ncols:]:
                    self._update_filters()
                log.debug(f'populated filter ui with {len(self._grid)} elements')
                return

        def __setitem__(self, key, value, /):
            if isinstance(value, (list, tuple)):
                for v in filter(lambda x: isinstance(x, pn.widgets.Widget), value):
                    self._valwatchers[v] = v.param.watch(
                            lambda _: self.param.trigger('_trigger'),
                            'value', queued=True, precedence=10
                            )
            elif isinstance(value, pn.widgets.Widget):
                self._valwatchers[value] = value.param.watch(
                        lambda _: self.param.trigger('_trigger'),
                        'value', queued=True, precedence=10
                        )

            self._grid[key] = value

        def __getitem__(self, key):
            return self._grid[key]

        # TODO: this function feels a little ugly, because it is long.
        #       Consider making easier digestible.
        def heuristic(self, data: Table):
            if not self._grid.objects or not self._grid[self._grid.ncols:]:
                log.info('no filter matrix present, noop')
                return

            log.info('determine filter values by heuristic')
            crude = [
                    w if isinstance(w, pn.widgets.IntInput) else w.object
                    for w in self._grid[self._grid.ncols:]
                    ]
            log.debug(f'found filters: {crude}')
            widgets = {}
            k = ''
            for v in crude:
                if isinstance(v, pn.widgets.IntInput):
                    widgets[k].append(v)
                else:
                    k = v
                    widgets[k] = []

            assert ('' not in widgets.keys())

            def opt_md(x, start, mode) -> int:
                ''' opt until number of 2sigma outliers does not improve
                this is when median does not remove more outliers '''
                log.info('run median heuristic')

                def loss(w):
                    foc = slice((w+1)//2, len(x)-(w+1)//2)
                    oneperc = max(len(x[foc]) // 100, 1)
                    halfperc = max(oneperc // 2, 1)
                    md = median_filter(x, w, mode=mode)

                    mn = uniform_filter1d(md, w*2, mode=mode)
                    sd = np.sqrt([
                        ((md[i-halfperc:i+(halfperc+1)] - mn[i])**2).sum() / (oneperc+1)
                        for i in range(foc.start+halfperc, foc.stop-halfperc)
                        ])
                    log.debug(f'{w=} {(sd > 2).sum() / len(sd)=}')
                    return (sd > 2).sum() / len(sd)

                wid0 = start
                ls0 = loss(wid0)
                wid1 = start + 2
                ls1 = loss(wid1)

                # do linear sweep as it ensures minimum width.
                while ls1 < ls0 and wid0 < len(x)//100:
                    wid0 = wid1
                    wid1 += 2
                    ls0 = ls1
                    ls1 = loss(wid1)

                log.debug(f'determine median width: {wid0}')
                return wid0

            def opt_gs(x, start, mode) -> int:
                ''' opt until average standard deviation does not improve
                this is when feature is dominating noise and not gaussian noise'''
                log.info('run gaussian heuristic')

                def loss(w):
                    foc = slice((w+1)//2, len(x)-(w+1)//2)
                    threeperc = max(len(x[foc]) // 33, 1)
                    onehalfperc = max(threeperc // 2, 1)
                    gs = gaussian_filter(x, w/3, mode=mode)

                    mn = uniform_filter1d(gs, w*2, mode=mode)
                    sd = np.sqrt([
                        ((gs[i-onehalfperc:i+(onehalfperc+1)] - mn[i])**2).sum() / (threeperc+1)
                        for i in range(foc.start+onehalfperc, foc.stop-onehalfperc)
                        ])
                    log.debug(f'{w=} {sd.mean()=}')
                    return sd.mean()

                wid0 = start
                ls0 = loss(wid0)
                wid1 = start + 2
                ls1 = loss(wid1)

                # do linear sweep as it ensures minimum width.
                log.debug(f'{len(x) // 33=}')
                while ls1 < ls0 and wid0 < len(x)//33:
                    wid0 = wid1
                    wid1 += 2
                    ls0 = ls1
                    ls1 = loss(wid1)

                log.debug(f'determine gauss width: {wid0}')
                return wid0

            def opt_sg(x, start, mode) -> tuple[int, int]:
                ''' opt until unimportant areas are not less noisy s.t. keeping
                important areas true. '''
                log.info('run savgol heuristic')
                dev = np.gradient(savgol_filter(x, start*3, 1, mode=mode))
                grad = (dev[-start:].mean() - dev[:start].mean()) * np.arange(len(dev)) / (len(dev)-1)
                nonlinearity = (dev - (dev[:start].mean() + grad))**2

                ## a,b,c: scl=a/(1+(b*[0..1])**2) + c

                a, b, c = 297/202, np.sqrt(101)/7, -95/202
                #        -> scl(0) = 1, scl(0.5) = 0.5, scl(1) = 0.01
                # a,b,c = 297/268, np.sqrt(67/8), -29/268
                #        -> scl(0) = 1, scl(0.5) = 0.25, scl(1) = 0.01
                # a,b,c = 2997/2668, np.sqrt(667/83), -329/2668
                #        -> scl(0) = 1, scl(0.5) = 0.25, scl(1) = 0.001
                # NOTE: first setting seems to work nicely after some testing.

                lenscl = a / (1 + (b * np.arange(len(nonlinearity[start+1:])) / (len(nonlinearity[start+1:])-1))**2) + c
                assert (lenscl.min() > 0.0)

                signif = nonlinearity
                signif[start+1:] *= lenscl
                signif[:start+1] *= 0.001
                if signif.sum() == 0.0:
                    sigif = np.full_like(signif, 1/len(signif))
                signif = (signif + maximum_filter1d(signif, (3*start+1)//2)) / 2

                if False and DEBUG:
                    log.debug('attempt to plot debug plot')
                    import matplotlib.pyplot as plt

                    plt.plot(signif)
                    plt.savefig('datasignif.png')
                    plt.clf()

                log.debug(f'{signif.max()=}, {signif.min()=}')

                assert (signif.shape == x.shape)

                def loss(w, o):
                    foc = slice(int((w+1)//2), int(len(x)-(w+1)//2))
                    signif_loc = signif[foc]

                    sg = savgol_filter(x, w, o, mode=mode)

                    dev = (np.abs(x - sg))
                    fid = dev[foc] * signif_loc

                    threeperc = max(len(x[foc]) // 33, 1)
                    onehalfperc = max(threeperc // 2, 1)

                    mn = savgol_filter(sg, w*2, 1, mode=mode)
                    sd = np.array([
                        ((sg[i-onehalfperc:i+onehalfperc] - mn[i])**2).sum() / (threeperc+1)
                        for i in range(foc.start+onehalfperc, foc.stop-onehalfperc)
                        ])
                    smooth = sd * (signif_loc.max() - signif_loc)[onehalfperc:-onehalfperc]

                    log.debug(f'{w=} {o=} {fid.sum():.4e} {smooth.sum():.4e}')
                    return fid.sum(), smooth.sum()

                fid_bench, _ = loss(start, 0)
                opt = (start, 1)
                _, ls = loss(*opt)

                def locopt(w, fid):
                    ''' returns (ord, loss),ord=0: no candidate, no fidelity '''
                    cnd = (0, np.inf)
                    for o in range(1, int(np.round(np.log(w)))+1):
                        f, l = loss(w, o)
                        if f <= fid and l < cnd[1]:
                            cnd = (o, l)
                            log.debug(f'accept {cnd=}')

                    return cnd

                log.debug(f'{len(x) // 10=}')
                wid = start
                test = locopt(wid, fid_bench)
                while test[0] > 0 and  wid < len(x)//10:
                    wid = int(max(1.1 * wid, wid+2) // 2) *  2 + 1
                    test = locopt(wid, fid_bench)
                    if test[1] < ls:
                        opt = (wid, test[0])
                        ls = test[1]
                        log.debug(f'set {opt=}')

                log.debug(f'determine sg width: {opt[0]}, ord: {opt[1]}')
                return opt

            if data.shape[1] < 100:
                log.warn('cannot optimize filter for such small dataset')
                return

            with batch_call_watchers(self):
                for lbl in data.labels[0]:
                    if lbl not in widgets:
                        continue

                    log.info(f'estimate filter values for {lbl}')

                    wdgs = widgets[lbl]
                    log.debug(f'{wdgs=}')
                    assert (len(wdgs) == 4)
                    mode = 'nearest'
                    x = norm1(data[lbl])

                    wdgs[0].value = opt_md(x, start=3, mode=mode)
                    wdgs[1].value = opt_gs(FLTFCT[0](data[lbl], wdgs[0].value), wdgs[0].value, mode=mode)
                    wdgs[2].value, wdgs[3].value = opt_sg(FLTFCT[1](FLTFCT[0](data[lbl], wdgs[0].value), wdgs[1].value), start=wdgs[1].value, mode=mode)
                log.info('estimated filter values')
                return

    ui_matrix = FilterGrid()

    @pn.io.hold()
    def setup_matrix(data: Table | None):
        if data is None:
            with batch_call_watchers(ui_matrix):
                ui_matrix.clear()
                return

        try:
            lbl_ys = ws.retrieve_aux('ys')
            if not lbl_ys:
                raise KeyError
        except KeyError:
            with batch_call_watchers(ui_matrix):
                ui_matrix.clear()
                return

        cur_filters = set(ui_matrix.filters.keys())
        log.debug(f"{cur_filters=}, {lbl_ys=}")

        if (len(lbl_ys)
            == len(cur_filters)
            == len(cur_filters.intersection(lbl_ys))):
            log.info(f'filter options stay same: {lbl_ys}')
            return

        end = data.shape[1] // 3
        if end < 1:
            end = 1

        log.debug(f'do setup matrix: {lbl_ys=}, {end=}')

        with batch_call_watchers(ui_matrix):
            ui_matrix.setup(lbl_ys, end=end)
            return

    bnd_matrix = pn.bind(setup_matrix, ws.parent.param.value, watch=True)

    ui_auto = pn.widgets.Button(name='Estimate values by heuristic')

    def estimate_values(*_):
        if ws.parent is not None and ws.parent.value is not None:
            ui_matrix.heuristic(ws.parent.value)
        else:
            log.warn('no data trace to find filter values for')

    bnd_autoestimate = pn.bind(estimate_values, ui_auto, watch=True)

    def _filter_line(x, filtersetting: list):
        md, gs, sgw, sgo = filtersetting
        return FLTFCT[2](FLTFCT[1](FLTFCT[0](x, md), gs), sgw, sgo)

    def apply_filters(self: WorkStep, data: Table | None, filters: dict[str, list]):
        log.info("apply filters")
        log.debug(f'{filters=}')

        if data is None:
            with batch_call_watchers(self):
                log.info('No parent data, cannot apply filters')
                self.value = None
                return

        try:
            lbl_ys = self.retrieve_aux('ys')
            if not lbl_ys:
                raise KeyError(f"found ys, but empty.: {lbl_ys}")
        except KeyError as e:
            log.info('No sensible selection: no ys')
            log.debug(e, exc_info=True)
            with batch_call_watchers(self):
                self.value = Table(data, labels=data.labels[0])
                return

        # log.debug(f"{filters=}, {lbl_ys=}")

        if len(lbl_ys) != len(set(filters).intersection(lbl_ys)):
            log.warn(f'filter options do not cover current labels, abort filtering')
            return

        # remove half the maximum filter, as data at margin is one sided.
        cut = (max(i for vs in filters.values() for i in vs) + 1) // 2
        assert (cut <= data.shape[1]//2)
        out = Table(
                [_filter_line(data[k], filters[k])[cut:-cut]
                 if k in filters.keys() else data[k][cut:-cut]
                 for k in data.labels[0]],
                data.labels)

        log.info(f'filtered data, reduced size by {cut} to {out.shape}')
        with batch_call_watchers(self):
            self.param.update({
                'aux': self.aux | {'filters_idx': filters},
                'value': out,
                })

    ws.work = MethodType(apply_filters, ws)
    bnd_work = pn.bind(ws.work, ws.parent.param.value, ui_matrix.param.filters, watch=True)

    ui = pn.Column(ui_auto, ui_matrix)

    if DEVEL:
        bnd_matrix()  # DEVEL loads data before setup, so do manual.
        ui_auto.value = True

    return pn.WidgetBox(text, ui, pn.bind(ws.view, ws.param.value, kind='deriv2'))


BODY.append(filtering(FILTERED))
#
ROIED = WorkStep(parent=FILTERED)


def setROI(ws: WorkStep):
    assert (ws.parent is not None)
    assert (id(ws.parent.aux) != id(ws.aux))

    ws.caption = 'Range of Interest'
    text = pn.pane.Markdown(r'''
## Range of Interest

Sometimes features are not unique in the dataset due various reasons.
<br>
This makes identification of an event harder by giving false positives.
<br>
By specifying a range of interest, false positives can be ignored.

* Select the rough range where the event occurs, leaving enough datapoints to
  consider.

<div class='red-box'>
<span style="color:DarkRed">

Selecting a too restrictive area might corrupt the results.
**The actual decision should be made by the program, not the user.**

Rejection of false positives can be done by the user by reasoning about received
features.
</span>
</div>
<div class='blue-box'>
<span style="color:DarkBlue">

The range of interest might be left to cover the entire data range until it is
discovered in the detection steps that there is an excessive amout of
false positives which require further specification of the ROI.
</span>
</div>
''', stylesheets=raw_css)

    ui = pn.widgets.slider.EditableRangeSlider(name='ROI')

    def setup_ui_roi(data: Table | None):
        if data is None:
            log.debug('cannot setup roi ui, no parent.')
            return

        try:
            lbl_x = ws.retrieve_aux('x')
            # log.debug(f"{ws.parent.retrieve_aux('x')=}, {data.labels=}, {ws.aux=}, {ws.parent.aux=}")
            log.debug(f"{lbl_x=}, {data.labels=}")
            if not lbl_x:
                raise KeyError
            log.debug(f"{data[lbl_x]=}")
            x = data[lbl_x]
        except KeyError:
            lbl_x = ['[index]']
            x = np.arange(data.shape[1])
        log.info(f"use axis '{lbl_x}' for roi selection from {x.min()} to {x.max()}.")

        log.debug(f'initial {ui.value=}, {ui.start=}, {ui.end=}')
        if ui.value[0] <= ui.start and ui.end <= ui.value[1]:
            # initial state was maxrange, so keep
            s, e = x.min(), x.max()
            val = (s, e)
        else:
            s, e = x.min(), x.max()
            val = (max(min(ui.value[0], e), s), min(max(ui.value[1], s), e))

        # TODO: do not know how to make this not "fail" setting start and end
        #       bounds and value if out of range in intermedeate step.
        #       Results in bad display, where slider ranges are stuck on left.
        # NOTE: problem does not occur when value is set to some value, only if
        #       it is left empty it seems.
        # NOTE: Maybe removing fixed_* before setting values helped?
        with batch_call_watchers(ui):
            ui.fixed_start, ui.fixed_end = None, None
            try:
                ui.param.update({
                    'name': f"ROI [{lbl_x[0]}]",
                    'start': s,
                    'end': e,
                    'fixed_start': s,
                    'fixed_end': e,
                    'value': tuple(max(min(i, e), s) for i in val),
                    })
            except ValueError:
                log.debug('exception happened, probably because of unhandled race in library')
            log.debug(f'final {ui.value=}, {ui.start=}, {ui.end=}')
            return

    bnd_ui = pn.bind(setup_ui_roi, ws.parent.param.value, watch=True)

    ws.aux['ROI'] = (0, 0)
    ws.aux['_ROI_idx'] = (0, 0)

    def updateROI(self, data: Table | None, rng: tuple):
        if data is None:
            log.debug('cannot ROI, no parent.')
            with batch_call_watchers(self):
                self.param.update({
                    'aux': self.aux | {'ROI': rng, '_ROI_idx': rng},
                    'value': None,
                    })
                return

        try:
            lbl_x = self.retrieve_aux('x')
            if lbl_x is None:
                raise KeyError
            lbl_x = lbl_x[0]
            x = data[lbl_x]
        except KeyError:
            lbl_x = '[index]'
            x = np.arange(data.shape[1])

        log.info(f"do roi on axis '{lbl_x}' ({x.min()} - {x.max()}) to {rng}.")
        start = int(np.argmax(x >= rng[0]))
        end = int(len(x) - np.argmax(x[::-1] <= rng[1]) - 1)
        log.debug(f"{start=}, {end=},  {x[start]=}, {x[end]=}")

        with batch_call_watchers(self):
            self.param.update({
                'aux': self.aux | {'ROI': rng, '_ROI_idx': (start, end)},
                'value': data,
                })
            return

    ws.work = MethodType(updateROI, ws)
    bnd_work = pn.bind(ws.work, ws.parent.param.value, ui, watch=True)

    # TODO: is basically dublicate of plot for workstep, try to unify.
    def plot(data: Table | None, legend=False):
        log.debug(f'try to plot the values: {data}')
        if data is None:
            return pn.pane.Markdown('No data loaded.')
        log.info(f'plot data with labels: {data.labels}')

        lbl_x: str = '[index]'
        x = np.arange(data.shape[1])
        try:
            lbl_x = ws.retrieve_aux('x')[0]
            assert (lbl_x in data.labels[0])
            x = data[lbl_x]
        except KeyError as e:
            log.warn('cannot deduce x axis, use index for view')
            log.debug(e, exc_info=True)

        lbl_ys: list[str] = []
        try:
            lbl_ys = ws.retrieve_aux('ys')
            assert (all(i in data.labels[0] for i in lbl_ys))
            ys = data[lbl_ys]
        except KeyError as e:
            log.warn('cannot deduce y axis, use all except x for view')
            log.debug(e, exc_info=True)
            lbl_ys = [i for i in data.labels[0] if i not in lbl_x]
            ys = data[lbl_ys]

        if ys.shape[0] == 0:
            return pn.pane.Markdown('No sensible selection: no ys')
        elif ys.size == 0:
            return pn.pane.Markdown('No sensible selection: no data left')

        try:
            roi = ws.retrieve_aux('_ROI_idx')
        except KeyError as e:
            log.warn('cannot deduce roi, use full')
            log.debug(e, exc_info=True)
            roi = (0, data.shape[1])

        log.debug(f'{roi=}')

        fcts =  [(lambda v: v, norm1),
                (lambda v: v, lambda v: norm1(derive(v, x))),
                (lambda v: v, lambda v: norm1(derive(v, x, 2)))]

        fig = Figure()
        try:
            fig.suptitle(ws.retrieve_aux('filename'))
        except KeyError:
            pass
        axes = fig.subplots(ncols=len(fcts))
        w, h = fig.get_size_inches()
        fig.set_size_inches(w * len(fcts), h * 1)
        for ax, (fx, fy) in zip(axes, fcts):
            for l in lbl_ys:
                ax.plot(fx(x), fy(data[l]), label=l, alpha=0.6)
                ax.plot(fx(x)[slice(*roi)], fy(data[l])[slice(*roi)],
                        label=l, alpha=0.6, linewidth=5)
            ax.set_xlabel(lbl_x)
        if legend:
            axes[0].legend(framealpha=0.2)

        log.debug(f'{fig.dpi=}, {fig.get_size_inches()=}')
        w, h = fig.get_size_inches()
        out = pn.pane.Matplotlib(fig, format='svg', tight=True, height=240)
        out.styles = {'margin': '0 auto'}
        return out

    if DEVEL:
        bnd_ui()
        ui.value = (5000, 9000)

    return pn.WidgetBox(text, ui, pn.bind(plot, ws.param.value, legend=False))


BODY.append(setROI(ROIED))


class Detection(param.Parameterized):
    ''' Detection method for nucleation event '''
    INSTANCES: list[Self] = []
    parent: WorkStep = param.Parameter()
    value = param.Parameter()

    aux: dict

    orders = ['principal', 'derivative']
    orderfcts = {'principal': lambda x, v: v,
                 'derivative': lambda x, v: derive(v, x)}

    def __init__(self, parent, caption, order='both'):
        super().__init__()
        self.parent = parent
        self.caption = caption
        self.value = {}
        self.aux = {}
        Detection.INSTANCES.append(self)

        assert (order == 'both' or order in self.orders)
        self.ui = {}
        if order == 'principal' or order == 'both':
            self.ui['principal'] = pn.widgets.MultiSelect(
                    name='Principal Traces', size=4
                    )
        if order == 'derivative' or order == 'both':
            self.ui['derivative'] = pn.widgets.MultiSelect(
                    name='First derivative Traces', size=4
                    )
        self.parent.param.watch(self._setup_select_opts, 'value')

        pn.bind(self._detect_processor, self.parent.param.value, *self.ui.values(), watch=True)

    def stringify(self) -> str:
        resstr = lambda itm: f"\t\t{itm[0]}: {itm[1]}"
        return f'\n{self.caption}\n' + f'\t{self.aux}\n' + '\n'.join(
                f'\t{k}:\n{"\n".join(map(resstr, v.items()))}'
                for k,v in self.value.items()
                )

    def _setup_select_opts(self, *_):
        try:
            opts = self.parent.retrieve_aux('ys')
        except KeyError as e:
            log.debug(e, exc_info=True)
            opts = []

        with ExitStack() as es:
            for i in self.ui.values():
                es.enter_context(batch_call_watchers(i))

            for ui in self.ui.values():
                ui.param.update({
                    'options': opts,
                    'size': max(len(opts), 4),
                    'value': [i for i in ui.value if i in opts],
                    })
                log.info(f"detect selector opts {ui.options}, values {ui.value}")
            return

    def _detect_processor(self, *_):
        log.info(f'determine features for {[i.value for i in self.ui.values()]}')
        out: dict[str, dict[str, list[float]]] = {}

        data = self.parent.value

        if data is None or data.size <= 0:
            self.value = out
            return

        lbl_x: str = '[index]'
        x = np.arange(data.shape[1])
        try:
            lbl_x = self.parent.retrieve_aux('x')[0]
            assert (lbl_x in data.labels[0])
            x = data[lbl_x]
        except KeyError as e:
            log.warn('cannot deduce x axis, use index for maxima')
            log.debug(e, exc_info=True)

        roi = (0, data.shape[1])
        try:
            roi = self.parent.retrieve_aux('_ROI_idx')
        except KeyError as e:
            log.warn('no ROI set, use full range')
            log.debug(e, exc_info=True)

        xmin, xmax = x[list(roi)]
        orders = [i for i in self.orders if i in self.ui.keys()]

        for ord in orders:
            fct = self.orderfcts[ord]
            out[ord] = {l:
                        [i for i in self.detect(fct(x, data[l]), x)
                         if xmin <= i <= xmax]
                        for l in self.ui[ord].value
                        }

        with batch_call_watchers(self):
            self.value = out
            log.debug(f'{self.value=}')
            return

    # should be changed by the implementation.
    def detect(self, data: np.ndarray, x: np.ndarray) -> list[float]:
        return []

    def view(self, pts: dict[str, dict[str, list]] | None, legend=True) -> pn.pane.Matplotlib | pn.pane.Markdown:
        log.debug(f'try to plot the detected points: {pts}')

        if pts is None:
            return pn.pane.Markdown('No features detected.')

        data: Table | None = self.parent.value

        if data is None:
            return pn.pane.Markdown('No data loaded.')
        log.info(f'plot data with labels: {data.labels}')

        lbl_x: str = '[index]'
        x = np.arange(data.shape[1])
        try:
            lbl_x = self.parent.retrieve_aux('x')[0]
            assert (lbl_x in data.labels[0])
            x = data[lbl_x]
        except KeyError as e:
            log.warn('cannot deduce x axis, use index for view')
            log.debug(e, exc_info=True)

        fig = Figure()
        try:
            fig.suptitle(self.parent.retrieve_aux('filename'))
        except KeyError:
            pass
        axes = fig.subplots(ncols=len(self.ui), squeeze=False)
        w, h = fig.get_size_inches()
        fig.set_size_inches(w * 2, h * 1)

        for ax, fct, knd in zip(
                axes[0],
                [lambda x:x, lambda v: derive(v, x)],
                ['principal', 'derivative']
                ):
            lbl_ys = list(pts[knd].keys())

            def colcycler():
                while True:
                    for c in map(lambda x: x['color'], mpl.rcParams['axes.prop_cycle']):
                        log.debug(f'use color: {c}')
                        yield c
            for l, c in zip(lbl_ys, colcycler()):
                ax.plot(x, norm1(data[l]), label=l, color=c, alpha=0.6)
                ax.plot(x, norm1(fct(data[l])), color=c, alpha=0.1)
                ax.vlines(pts[knd][l], 0, 1, color=c, alpha=0.4)
            ax.set_xlabel(lbl_x)
            ax.set_title(knd)
            if legend:
                ax.legend(framealpha=0.2)

        log.debug(f'{fig.dpi=}, {fig.get_size_inches()=}')
        w, h = fig.get_size_inches()
        out = pn.pane.Matplotlib(fig, format='svg', tight=True, height=240)
        out.styles = {'margin': '0 auto'}

        txt = pn.pane.Markdown(
                '\n\n'.join(
                    f'### {k}:\n'
                    + '\n\n'.join(map(str,pt.items())) for k,pt in pts.items()),
                sizing_mode='stretch_width'
                )
        return pn.Row(out, txt)


BODY.append(pn.pane.Markdown(r'''
## Detection

In general, the measurement data $$I(x)$$ is assumed to show ideal behaviour
$$I_{\text{ideal}}(x)$$ up until the point of nucleation $$x_0$$, where a
nonideal signal contribution $$I_{\text{nonideal}}(x)$$ is observable.

$$
I(x) = {\Bigg\\{}
\begin{eqnarray}
I_{\text{ideal}}(x)                          ~~~  x \lt x_0   \\\\
I_{\text{ideal}}(x) + I_{\text{nonideal}}(x) ~~~  x \geq x_0
\end{eqnarray}
$$

The aim is to determine $$x_0$$ from the time trace data.


The measurement data itself can be considered as a principal signal, or as an
integration result of the principal signal.
<br>
Thus, methods for analizing the principal signal and the first derivative
are provided.

<div class='blue-box'>
<span style="color:DarkBlue">

Which trace is applicable for which method is up to the operator knowledge
and intuition.
<br>
This program just guarantees the results are derived from strict application of
the methodology.
</span>
</div>
''', stylesheets=raw_css))


RES_MAX = Detection(ROIED, 'Detection: Extrema')


def getmax(res: Detection):
    text = pn.pane.Markdown(r'''
## Detection: Extrema

Taking maxima for example:
Some of the measurement signals $$I_{\text{ideal}}(x)$$ are to assumed to be
steadily non-decreasing. The occurance of an event then leads to a nonideal
signal contribution that reduces the signal.

The point of nucleation can be determined by estimating the (local) maxima by

$$
I(x_0) \geq I(x) ~ \forall x : \vert x - x_0 \vert \leq \Delta x
\Rightarrow \text{local maximum at position } x_0
$$

within the neighborhood spanned by the considered margin of $$\Delta x$$ for
each possible candidate for $$x_0$$ in the abscissa.

Analog for minima.

For the first derivative, this translates to a highest change rate in the
principal trace.
''', stylesheets=raw_css)

    ui_wid = pn.widgets.FloatInput(name="margin of x",
                                   value=1800, sizing_mode='stretch_width')

    bnd_wid = pn.bind(res._detect_processor, ui_wid, watch=True)

    def extrema(self, y: np.ndarray, x: np.ndarray):
        assert (y.ndim == 1)
        assert (x.ndim == 1)

        wid = ui_wid.value if ui_wid.value is not None else 0
        try:
            step = self.parent.retrieve_aux('xstep')
        except KeyError as e:
            step = 0.0
            log.error('no xstep set, use idx')
            log.debug(e, exc_info=True)
        if step <= 0.0:
            step = 1
        size = max(int(wid // step), 1)
        log.debug(f'use window width {ui_wid.value}, stepwidth {step} -> idxs {size}')

        out = []
        for sign in [lambda v:v, lambda v: -1 * v]:
            extvals = sign(maximum_filter1d(sign(y), size=size))
            out.extend([float(i) for i in x[np.argwhere(y == extvals)][:,0]])

        self.aux.update({u.name: u.value for u in [ui_wid]})
        return out

    res.detect = MethodType(extrema, res)

    if DEVEL:
        res._setup_select_opts()
        res.ui['principal'].value = ['Ca-Potential [mV]', 'n(free Ca) [mmol]']
        res.ui['derivative'].value = ['Transmittance [mV]']
        # ui_wid.value = 2400

    return pn.WidgetBox(text, pn.Row(*res.ui.values(), ui_wid), pn.bind(res.view, res.param.value))


BODY.append(getmax(RES_MAX))


RES_INF = Detection(ROIED, 'Detection: Inflection')


def getinf(res: Detection):
    text = pn.pane.Markdown(r'''
## Detection: Inflection

Some of the measurement signals $$I_{\text{ideal}}(x)$$ are to assumed to have a
constant curvature trend. The occurance of an event then leads to a nonideal
signal contribution that changes the curvature of the signal.

The point of nucleation can be determined by estimating the inflection points
given by

$$
\frac{\partial^2 I(x_0)}{\partial x^2} = 0,
\frac{\partial^3 I(x_0)}{\partial x^3} \neq 0
\Rightarrow \text{inflection at position } x_0
$$

*There is a special case of 'inflection', that does not change the curvature
 but only 'stalls' the curve. For the sake of feature detection this is
 considered an inflection.*

*An inflection in the principal and an extremum in the derivative, as determined
 in a previous step, might be the same. The difference is in the justification
 on how the event is determined and differing implementation.*

For the first derivative, this does likely not translate to a concise feature,
but it is often times a 'halfway bend point' in the principal, where the signal
change rate decreases and increases again after the event.
''', stylesheets=raw_css)

    ui_wid = pn.widgets.FloatInput(name="margin of x",
                                   value=1800, sizing_mode='stretch_width')

    bnd_wid = pn.bind(res._detect_processor, ui_wid, watch=True)

    def inflection(self, y: np.ndarray, x: np.ndarray):
        assert (y.ndim == 1)
        assert (x.ndim == 1)

        wid = ui_wid.value if ui_wid.value is not None else 0
        try:
            step = self.parent.retrieve_aux('xstep')
        except KeyError as e:
            step = 0.0
            log.error('no xstep set, use idx')
            log.debug(e, exc_info=True)
        if step <= 0.0:
            step = 1
        size = max(int(wid // step), 1)
        log.debug(f'use window width {ui_wid.value}, stepwidth {step} -> idxs {size}')

        out = []
        for sign in [lambda v:v, lambda v: -1 * v]:
            # sg filter: even out deviation noise introduced, amplify extrema
            y_amp = savgol_filter(derive(y,x), size//2, 2)
            extvals = sign(maximum_filter1d(sign(y_amp), size=size))
            out.extend([float(i)
                        for i in x[np.argwhere(y_amp == extvals)][:,0]])

        self.aux.update({u.name: u.value for u in [ui_wid]})
        return out

    res.detect = MethodType(inflection, res)

    if DEVEL:
        res._setup_select_opts()
        res.ui['principal'].value = []  # ['pH', 'Transmittance [mV]']
        res.ui['derivative'].value = ['pH', 'Conductivity [mS/cm]', 'Transmittance [mV]']
        #ui_wid.value = 2400

    return pn.WidgetBox(text, pn.Row(*res.ui.values(), ui_wid), pn.bind(res.view, res.param.value))


BODY.append(getinf(RES_INF))


RES_POP = Detection(ROIED, 'Detection: Population deviation')

def getpop(res: Detection):
    text = pn.pane.Markdown(r'''
## Detection: Population deviation

The measurement signal $$I_{\text{ideal}}(x)$$ points are assumed to be
describable by a mean $$\mu$$ and a standard deviation $$\sigma$$. This includes
random noise contributions which are not due to the occurance of an event.
The occurance of an event leads to a unlikely deviation from this description.

A point of nucleation can be determined by estimating the probability of not
expecting a certain sensor reading given the previously observed signal

$$
\mathbb{P}(\text{nucleation at } x_0) =
1 - \mathbb{P}(I(x_0) \vert \mu_{x_0}, \sigma_{x_0})
$$

with the previously estimated expected sensor reading $$\mu_{x_0}$$ and expected
deviation $$\sigma_{x_0}$$ up to the observed point.
<br>
This is a Bayesian approach which determines the disparity between the expected
sensor reading and the actual sensor reading.

Taking the Chebychev bound for probabilities

$$
\mathbb{P}(\vert I - \mu \vert \geq k\sigma) \leq \frac{1}{k^2}
$$

the probability of encountering a value deviating from the mean by a given
multiple of the standard deviation can be upper bounded.
<br>
One convenient fact about the chebychev bound is that it bounds data scatter by
the expected scattering $$\sigma$$ to a probability of $$1$$, thus considering
readings in this range as probable and expected. Further, the chebychev bound is
valid for any probability distribution for which a mean and a variance exist, so
a minimal amount of assumptions about the underlying nature of the data have to
be made.
<br>
A disadvantage could be that it is a rather weak bound in comparison to
probabilities given when assuming a normal distribution of the data, which leads
to false negatives.

As the measurement signal might drift over time, a finite number of elements are
considered as *memory* for estimation of $$\mu_{x_0}$$ and $$\sigma_{x_0}$$.

As the method is insensitive to gradual changes in the signal but sensitive to
huge outliers, compound probability of a certain *detection length* is used to
account for slowly changing signals.


For the first derivative, this translates to a significant change in the change
rate in the principal trace.

<div class='blue-box'>
<span style="color:DarkBlue">

* The **length of memory** should be long enough to generate a reliable
  statistics of prior points. It is advisable to consider at least an order of
  magnitude more points than for the event detection window. Too long memory
  could lead to false negatives in drifting data.

* The **event detection window** should be as small as possible while still
  delivering reasonable results. Too small will detect events to late if at all,
  too big will give false positives.
  A reading with probability of 0.001 is very improbable and likely an outlier,
  whereas five consecutive readings with a probability of 0.25 is more probable
  in case of an event and less likely observed as an outlier.

* For estimating the **probability** for which to detect an event, as a rule of
  thumb, the chosen probability should be orders of magnitude lower than the
  occurance by chance given the length of memory. i.e. in a simplified bad
  example:
  Setting the threshold to 0.01 translates to 1 in 100 samples. So it is not a
  good threshold for a memory length of 100 samples, as one such event is
  actually expected.

$$
\\# \text{events} \propto
\frac{1}{\text{memory window}} \cdot \text{detection window}
\cdot \text{probability}
$$
</span>
</div>
''', stylesheets=raw_css)

    ui_mem = pn.widgets.FloatInput(name="memory length", value=2400, start=0, sizing_mode='stretch_width')
    bnd_mem = pn.bind(res._detect_processor, ui_mem, watch=True)

    ui_det = pn.widgets.FloatInput(name="detection length", value=120, start=0, sizing_mode='stretch_width')
    bnd_det = pn.bind(res._detect_processor, ui_det, watch=True)

    ui_trg = pn.widgets.FloatInput(name="Probability",
                                   value=1e-5, start=0, end=1, step=1e-5,
                                   format=BasicTickFormatter(power_limit_high=1,
                                                             power_limit_low=-3,
                                                             precision=2),
                                   sizing_mode='stretch_width')
    bnd_det = pn.bind(res._detect_processor, ui_trg, watch=True)

    def population(self, y: np.ndarray, x: np.ndarray, probsigmafct=chebychev):
        assert (y.ndim == 1)
        assert (x.ndim == 1)

        acc = np.cumsum(y)

        mem = ui_mem.value if ui_mem.value is not None else 0
        try:
            step = self.parent.retrieve_aux('xstep')
        except KeyError as e:
            step = 0.0
            log.error('no xstep set, use idx')
            log.debug(e, exc_info=True)
        if step <= 0.0:
            step = 1
        size = max(int(mem // step), 1)
        log.debug(f'use memory window width {ui_mem.value}, stepwidth {step} -> idxs {size}')
        if size <= 1:
            log.warn(f'filter size is unrealistic: size {size}, is corrected to 2')
            size = 2
        elif len(y) < size:
            log.warn(f'filter size is unrealistic: size {size}, is corrected to {len(y)}')
            size = len(y)

        mean_walk = np.concatenate([
            acc[:size] / np.arange(1, size+1),
            (acc[size:] - acc[:-size]) / size
            ])
        assert (len(mean_walk) == len(y))

        sqdev_acc = np.cumsum((y - mean_walk)**2)
        std_walk = np.sqrt(np.concatenate([
            [0],
            sqdev_acc[1:size] / np.arange(1, size),
            (sqdev_acc[size:] - sqdev_acc[:-size]) / (size-1)
            ]))
        assert (len(std_walk) == len(y))

        sigma_off = np.zeros_like(y)
        assert (std_walk[0] == 0.0)
        sigma_off[1:] = np.divide(y[1:] - mean_walk[:-1], std_walk[:-1],
                out=np.zeros_like(y[1:]), where=std_walk[:-1]>0.0
                )
        # if sigma is 0 but value unexpected: give it a 'six sigma' deviation.
        mask = np.logical_and(std_walk[:-1] <= 0.0, (y[1:] - mean_walk[:-1]) != 0)
        sigma_off[1:][mask] = 6
        assert (len(sigma_off) == len(y))

        det = ui_det.value if ui_det.value is not None else 0
        size = max(int(det // step), 1)
        log.debug(f'use detection window width {ui_det.value}, stepwidth {step} -> idxs {size}')
        if len(y) < size:
            log.warn(f'filter size is unrealistic: size {size}, is corrected to {len(y)}')
            size = len(y)

        # do explicit cummulative product every time to prevent overflow.
        probs = np.array([
            np.prod(probsigmafct(np.abs(sigma_off[i:i+size])))
            for i,_ in enumerate(sigma_off)
            ])
        assert (len(probs) == len(y))

        trg = ui_trg.value if ui_trg.value is not None else 0
        trg = min(max(trg, 0.0), 1.0)

        # give out starting point of a event that triggers.
        idxs = np.argwhere(probs <= trg).flatten()
        idxs = list(idxs[0:1]) + [j
                                  for i,j in zip(idxs[:-1],idxs[1:])
                                  if i+size < j]

        if False and DEBUG:
            log.debug('attempt to plot debug plot')
            import matplotlib.pyplot as plt

            #plt.plot(x, y)
            #plt.plot(x, mean_walk)
            #plt.plot(x, std_walk)
            #plt.plot(x, sigma_off)
            plt.plot(x, np.log10(probs))
            plt.savefig('proptest.png')
            plt.clf()

        self.aux.update({u.name: u.value for u in [ui_mem, ui_det, ui_trg]})
        return [float(i) for i in x[idxs]]

    res.detect = MethodType(population, res)

    if DEVEL:
        res._setup_select_opts()
        res.ui['principal'].value = ['pH', 'Transmittance [mV]']
        res.ui['derivative'].value = ['pH', 'Conductivity [mS/cm]', 'Transmittance [mV]']
        # ui_mem.value = 2400

    return pn.WidgetBox(text, pn.Row(*res.ui.values(), pn.Column(ui_mem, ui_det, ui_trg)), pn.bind(res.view, res.param.value))


BODY.append(getpop(RES_POP))


RES_LIN_APX = Detection(ROIED, 'Detection: Segmentation by piecewise linear approximation')


def getlinapx(res: Detection):
    text = pn.pane.Markdown(r'''
## Detection: Segmentation by piecewise linear approximation

Assuming the undisturbed measurement data data can be approximated by a straight
line from the first to the last data point.
<br>
The introduction of an event in the data disrupts the quality of this
approximation, introducing the need for a piecewise linear approximation with
the event point as an additional anchor point for the straight lines.

The event points are determined iteratively by introducing a break point at the
point which has the maximum orthogonal distance $$d(m, c, (x,I(x)))$$ for the
data point $$(x, I(x))$$ from the line $$\hat{I} = m \cdot x + c$$ of the
corresponding segment given by the previously determined break points.

$$
d(m, c, (x,I(x))) = \frac{\vert m \cdot x + c - I(x) \vert}{\sqrt{m^2 + 1}}
$$

For the first derivative, this translates to the principal trace being
approximated by a piecewise quadratic line.

<div class='red-box'>
<span style="color:DarkRed">

This is neither a deming regression nor a global fit of line segments to the
data. It is a heuristic that greedily and iteratively segments the line by
adding a segment node at the data point currently worst described by the
segments.

The method is sensitive to the global shape of the data.
</span>
</div>

<div class='blue-box'>
<span style="color:DarkBlue">

The break points are introduced 'most significant first'. In ideal data, only
one break point and two segments are needed (before event and after event).
<br>
In reality however, there are often other underlying factors that skew the
measurement signal, so there are more significant deviations and more segments
are required to detect an event.
</span>
</div>
''', stylesheets=raw_css)

    ui_cnt = pn.widgets.IntInput(name="Segment count",
                                 value=5, start=2, sizing_mode='stretch_width')
    bnd_det = pn.bind(res._detect_processor, ui_cnt, watch=True)

    def multilin(self, y: np.ndarray, x: np.ndarray):
        assert (y.ndim == 1)
        assert (x.ndim == 1)

        segmentcnt = np.abs(ui_cnt.value if ui_cnt.value is not None else 1)

        def dist(m, c, x0, y0):
            return np.abs(m * x0 + (-1 * y0) + c) / np.sqrt(m**2 + 1)

        def gethotspot(s, e) -> tuple:
            log.debug(f'{s=}, {e=}')
            m = np.gradient(y[[s,e]], x[[s,e]])[0]
            c = y[s] - m * x[s]
            loss = dist(m, c, x[s:e+1], y[s:e+1])
            hs = np.argmax(loss)
            log.debug(f'{hs}, {loss[hs]}, {loss.max()} {m}, {c}')
            return (s + hs, loss[hs])

        idxs = [0, len(y) - 1]
        while len(idxs) < segmentcnt + 1:
            log.debug(idxs)
            hotspot = (None, 0)
            for s,e in zip(idxs[:-1], idxs[1:]):
                log.debug(f'outer {s=}, {e=}')
                test = gethotspot(s, e)
                if hotspot[1] < test[1]:
                    hotspot = test
            if hotspot[0] is None:
                # did not find a hotspot which is not loss=0 -> end process.
                break
            for i,v in enumerate(idxs):
                if v > hotspot[0]:
                    log.debug(f'{v}, {hotspot}')
                    break
            idxs.insert(i, hotspot[0])

        if False and DEBUG:
            log.debug('attempt to plot debug plot')
            import matplotlib.pyplot as plt

            plt.plot(x, y)
            plt.plot(x[idxs], y[idxs], marker='o')
            plt.savefig('lintest.png')
            plt.clf()

        self.aux.update({u.name: u.value for u in [ui_cnt]})
        return [float(i) for i in x[idxs[1:-1]]]

    res.detect = MethodType(multilin, res)

    if DEVEL:
        res._setup_select_opts()
        res.ui['principal'].value = ['pH', 'Ca-Potential [mV]', 'Conductivity [mS/cm]', 'Transmittance [mV]', 'n(free Ca) [mmol]']
        res.ui['derivative'].value = ['Transmittance [mV]']

    return pn.WidgetBox(text, pn.Row(*res.ui.values(), ui_cnt), pn.bind(res.view, res.param.value))


BODY.append(getlinapx(RES_LIN_APX))


RES_LIN_REG = Detection(ROIED, 'Detection: Segmentation by piecewise linear regression')


def getlinreg(res: Detection):
    text = pn.pane.Markdown(r'''
## Detection: Segmentation by piecewise regression


Assuming the undisturbed measurement data data can be described by a straight
line.

$$
\hat{I}(x) = m \cdot x + c
$$

The introduction of an event in the data changes the trend of the data with the
points after the event being described by a differing straight line.

$$
\hat{I}(x)
 = {\Bigg\\{}
\begin{eqnarray}
m_1 \cdot x + c_1                          ~~~  x \lt x_0   \\\\
m_2 \cdot x + c_2                          ~~~  x \geq x_0
\end{eqnarray}
$$

The event points are determined by estimating the regression line before and
after the event and determining the intersection of these lines.

$$
m = \frac{(\sum_{x \in X} x - \mu_X) \cdot (\sum_{y \in I} y - \mu_I)}
         {(\sum_{x \in X} x - \mu_X)^2}
$$
<br>
$$
c = - m * \mu_X
$$

and

$$
x_0 =\frac{c_2 - c_1}{m_1 - m_2}
$$


As data sometimes has smeared response, there is a *slack* variable which allow
the optimization to ignore a ratio of the values at the margins of the tested
section.

For the first derivative, this translates to a description of the principal as
piecewise quadratic functions.

<div class='blue-box'>
<span style="color:DarkBlue">

In case the lines never intersect or intersect in an unreasonable positon, the
determined split point is chosen as the event.

Further, malformed data might yield bad results, even though there exists a good
result.
This is because the optimization is greedy and because of certain data shapes,
it might tip into the given result.

To reduce influence of badly formed data, this method is ROI informed. It only
considers the data inside the ROI.

The result and its quality might be influenced by the amount of data included in
the ROI.

As there is the slack variable, the ROI does not have to be chosen with high
precision.

It is sufficient to adjust the slack variable so the optimization can ignore
unfit data at the margins of the ROI if needed.
</span>
</div>

<div class='red-box'>
<span style="color:DarkRed">

A slack value of 1 means every data point is allowed to be ignored.
Most likely, slack should never be set to 1, as it is hard to justify this
setting and there is no guarantee the result is not a random number.

Further, as the method is greedy, too high slack is easily exploited to give
optimal but nonsensical results.
As a rule of thumb: changing the ROI slightly should have no considerable effect
on the result, otherwise the result is not reliable.
</span>
</div>
''', stylesheets=raw_css)

    ui_slk = pn.widgets.FloatInput(name="Slack", value=0.1, start=0, end=1, sizing_mode='stretch_width')
    bnd_slk = pn.bind(res._detect_processor, ui_slk, watch=True)

    def pwln(self, y: np.ndarray, x: np.ndarray):
        assert (y.ndim == 1)
        assert (x.ndim == 1)

        slack = np.abs(ui_slk.value if ui_slk.value is not None else 0)

        roi = (0, len(x))
        try:
            roi = self.parent.retrieve_aux('_ROI_idx')
        except KeyError as e:
            log.warn('no ROI set, use full range')
            log.debug(e, exc_info=True)

        def loss(x, y, start, stop, slack=slack, cache={}):
            assert (x.size == y.size)

            if (start, stop) in cache:
                return cache[(start, stop)]

            s, e = start, stop

            overshoot = 0
            if e <= s:
                overshoot += (abs(e - s) + 1)**2
                tmp = e
                e = s
                s = tmp
            if s <= 0:
                overshoot += 1/2 * abs(0 - start)**2
                s = 0
            if e > len(y):
                overshoot += 1/2 * abs(len(y) - stop)**2
                e = len(y)

            # TODO: this might not be needed anymore with the mse calculation
            #       extension to force the full range.
            # NOTE: keep, seems to be useful in extending range.
            slackpenalty = max(0, (1 - slack) * len(y) - len(y[s:e]))

            if len(y) < 1:
                mse = 0
            elif len(y[s:e]) < 1:
                mse = (y**2).mean()
            elif len(y[s:e]) < 2:
                mse = ((y - y[s:e].mean())**2).mean()
            elif len(y[s:e]) < len(y) * (1-slack):
                # range too small, so extend it. this prevents too small loss
                # by selecting a small range that has mse=0
                m, c = linreg(x[s:e], y[s:e])
                stp = max(1, ((1-slack) * len(y) - len(y[s:e]) + 1) //2)
                ext_low = int(max(0, s-stp))
                ext_high = int(min(len(y), ext_low + 2*stp + len(y[s:e])))
                ext_low = int(max(0, ext_high - stp*2 -  len(y[s:e])))
                mse = ((y[ext_low:ext_high] - (m * x[ext_low:ext_high] + c))**2).mean()
            else:
                m, c = linreg(x[s:e], y[s:e])
                mse = ((y[s:e] - (m * x[s:e] + c))**2).mean()

            obj = (
                mse
                + np.sqrt(mse * slackpenalty) / 10  # penalty for 'too short'
                + mse * overshoot # penalty for overextending the range
            )

            cache[(start, stop)] = obj

            return obj

        def gradient(fct, x, y, arg, cache={}):
            bases = [[1 if i == e else 0 for i,_ in enumerate(arg)]
                     for e,_ in enumerate(arg)]

            return np.array([
                fct(x, y, *(arg + e), cache=cache) - fct(x, y, *(arg - e), cache=cache)
                for e in bases
                ])
            # grad0 = (fct(x,y, *(arg + [1,0]), cache=cache) - fct(x,y, *(arg - [1,0]), cache=cache))/2
            # grad1 = (fct(x,y, *(arg + [0,1]), cache=cache) - fct(x,y, *(arg - [0,1]), cache=cache))/2
            # return np.array([grad0, grad1])


        def intGD(fct, x, y, init, steps=100):
            cache = {}
            arg = np.asarray(init, dtype=int)
            fct(x, y, *arg, cache=cache)

            for _ in range(steps):
                g = -1 * gradient(fct, x, y, arg, cache)
                g[(arg + np.sign(g) < 0) | (arg + np.sign(g) > len(y))] = 0
                #log.debug(f'{arg=} {g=} {(arg + np.sign(g) < 0) | (arg + np.sign(g) > len(y))}')
                if abs(g).max() <= 0:
                    break
                g = (len(y)/2) * g / abs(g).max()
                #log.debug(f'{g=}')

                while (
                        not all(0 <= i <= len(y)
                                for i in (arg + np.round(g).astype(int)))
                        or (abs(np.round(g)).max() > 1
                            and
                            fct(x, y, *arg, cache=cache) < fct(x, y, *(arg + np.round(g).astype(int)), cache=cache)
                            )
                        ):
                    g *= 3 / 4

                if abs(np.round(g)).max() > 1:
                    arg += np.round(g).astype(int)
                else:
                    arg += np.round(g / abs(g).max()).astype(int)

            try:
                argmin = min(filter(lambda k: 0 <= k[0] < k[1] <= len(y), cache),
                        key=cache.get)
            except ValueError:
                argmin = np.asarray(init, dtype=int)

            return argmin, fct(x, y, *argmin, cache=cache)

        def loss_segmentation(x, y, b):
            sse = 0
            _, err = intGD(loss, x[:b+1], y[:b+1], [0, len(y[:b+1])])
            sse += err * len(y[:b+1])

            _, err = intGD(loss, x[b:], y[b:], [0, len(y[b:])])
            sse += err * len(y[b:])

            return sse

        def sectioning(fct, x, y, l, r, resmag=0, cache={}):
            logging.debug(f'{l=}, {r=}')

            if l > r:
                raise ValueError('wrong order of left and right margin.')
            elif l == r:
                # log.debug(cache)
                return l
            elif np.log10(abs(r-l)) < resmag:
                return l + (r-l) // 2

            step = (r-l) // 4
            if step <= 0:
                step = 0
                cds = [i for i in range(l, r+1)]
            else:
                cds = [i for i in range(l, r-step+1, step)] + [r]

            logging.debug(f'{cds=}, {step=}')

            for c in cds:
                if c not in cache:
                    cache[c] = fct(x, y, c)

            argopt = np.argmin([cache[c] for c in cds]).flatten()[0]
            logging.debug(f'{argopt=}')

            return sectioning(fct,
                x, y,
                max(cds[argopt]-step, 0), min(cds[argopt]+step, len(x)),
                resmag, cache=cache
            )

        log.debug('start calculations')

        xroi, yroi = x[slice(*roi)], y[slice(*roi)]

        # reduce length, while ensuring first and last element are in
        # because linreg is slow and scales with data length.
        target = 250
        step = max(1, int(np.ceil(len(xroi) / (target-1))))
        assert (step < target)
        prune_idx = list(range(0, len(xroi), step))
        if not prune_idx or prune_idx[-1] != len(xroi)-1:
            prune_idx += [len(xroi) - 1]

        xroi = xroi[prune_idx]
        yroi = yroi[prune_idx]

        split_idx = sectioning(loss_segmentation,
                               xroi, norm1(yroi), 0, len(yroi))
        log.debug(f'0 | {split_idx=} | {len(yroi)}')
        if split_idx <= 0 or split_idx >= len(yroi) - 2:
            return [float(xroi[max(0, min(split_idx, len(yroi)-1))])]

        idx, _ = intGD(loss,
                       xroi[:split_idx+1], yroi[:split_idx+1],
                       [0, len(yroi[:split_idx+1])])
        m1, c1 = linreg(xroi[:split_idx+1][slice(*idx)],
                        norm1(yroi[:split_idx+1][slice(*idx)]))

        idx, _ = intGD(loss,
                       xroi[split_idx:], yroi[split_idx:],
                       [0, len(yroi[split_idx:])])
        m2, c2 = linreg(xroi[split_idx:][slice(*idx)],
                        norm1(yroi[split_idx:][slice(*idx)]))

        log.info(f'determine lines: {m1,c1=}, {m2,c2=}')

        if m1 == m2:
            sect = (x < xroi[split_idx]).sum()
        else:
            xval = (c2 - c1) / (m1 - m2)
            sect = (x < xval).sum()
            log.info(f'determine intersect: {xval}')

        if not (roi[0] <= sect <= roi[1]):
            log.warn(f'estimated lines intersect outside range: {roi[0]} | {sect=} | {roi[1]}, set to split index')
            sect = (x < xroi[split_idx]).sum()

        idx = [int(sect)]

        self.aux.update({u.name: u.value for u in [ui_slk]})
        return [float(i) for i in x[idx]]

    res.detect = MethodType(pwln, res)

    if DEVEL:
        res._setup_select_opts()
        res.ui['principal'].value = ['pH', 'Ca-Potential [mV]', 'Conductivity [mS/cm]', 'Transmittance [mV]', 'n(free Ca) [mmol]']  # ['pH', 'Conductivity [mS/cm]', 'Transmittance [mV]']
        res.ui['derivative'].value = ['pH', 'Conductivity [mS/cm]', 'Transmittance [mV]']

    return pn.WidgetBox(text, pn.Row(*res.ui.values(), ui_slk), pn.bind(res.view, res.param.value))


BODY.append(getlinreg(RES_LIN_REG))
#


BODY.width = 800
for e in BODY.objects:
    e.sizing_mode = 'stretch_width'


storebtn = pn.widgets.Button(name='Store Results', icon='device-floppy', icon_size='1.5em')

def store(*_):
    name = RAWDATA.retrieve_aux('filename')
    if name is None:
        log.warn('no file found, cannot save')
        return
    log.info(f'save state for {name}')
    name = name.replace('.', '')

    dets = [o for o in Detection.INSTANCES]
    if not len(set(d.parent for d in dets)) == 1:
        log.debug(f'{[dets]}')
        log.debug(f'{[d.parent for d in dets]}')
        log.warn('nonlinear datatrace. should not happen, cannot save')
        return

    parents = []
    cur = dets[0].parent
    while cur.parent is not None:
        assert (isinstance(cur, WorkStep))
        parents.append(cur.parent)
        cur = cur.parent

    params = []
    for o in parents[::-1]:
        params.append(o.stringify())

    for o in dets:
        params.append(o.stringify())

    params: str = '\n'.join(params)

    log.debug(params)

    ts = datetime.now().isoformat(timespec="milliseconds")
    ts = ts.replace(':', '').replace('.', 'p')
    outdir = Path.cwd() / f'{ts}-{name}'
    if outdir.exists():
        log.warning(f"output directory exists: {outdir}")

    # write
    outdir.mkdir(parents=True)
    (outdir / f"{name}-params.txt").write_text(params)
    # forward declared layout, is template used to display.
    # NOTE: using 'BODY' seems to not include the plots, so do not use that.

    layout.save(outdir / f'{name}-noninteractive_snapshot.html', resources=INLINE)
    if FILTERED.value is not None:
        delimiter = FILTERED.retrieve_aux('delimiter')
        if delimiter is None:
            delimiter = ','
        header = FILTERED.value.labels[0]
        if header is None:
            header = ''
        else:
            header = delimiter.join(header)

        np.savetxt(outdir / f'{name}-filtered.csv', FILTERED.value.T,
                   delimiter=delimiter, header=header, comments='', fmt='%.5e')
    log.info(f'saved to {outdir}')


storebtn.on_click(store)

if False and DEVEL:
    t_end = time.time()
    BODY.append(f'''
TIME

inittime   : {t_start - t_init}
<br>
startuptime: {t_end - t_start}
''')
    log.info('\n\n Write timing output \n\n')

layout = pn.template.VanillaTemplate(
        title='Reproducible Nucleation Event Detection',
        header=[pn.layout.HSpacer(), storebtn],
        main=[BODY],
        )


layout.servable()
