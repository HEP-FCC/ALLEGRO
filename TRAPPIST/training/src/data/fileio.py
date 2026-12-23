import math
import awkward as ak
import tqdm
import traceback
from src.data.tools import _concat_records
from src.logger.logger import _logger


def _slice_record(record, start, stop):
    sliced_fields = {}
    for field in record.fields:
        sliced_fields[field] = record[field][start:stop]
    return ak.Record(sliced_fields)

def _read_parquet(filepath, load_range=None):
    outputs = ak.from_parquet(filepath)
    len_outputs = len(outputs["X_hit"])
    if load_range is not None:
        start = math.trunc(load_range[0] * len_outputs)
        stop = max(start + 1, math.trunc(load_range[1] * len_outputs))
        outputs = _slice_record(outputs, start, stop)

    return outputs


def _read_files(filelist, load_range=None, show_progressbar=False, **kwargs):
    import os
    table = []
    if show_progressbar:
        filelist = tqdm.tqdm(filelist)
    for filepath in filelist:
        ext = os.path.splitext(filepath)[1]
        if ext not in ('.h5', '.root', '.awkd', '.parquet'):
            raise RuntimeError('File %s of type `%s` is not supported!' % (filepath, ext))
        try:
                a = _read_parquet(filepath, load_range=load_range)
        except Exception as e:
            a = None
            _logger.error('When reading file %s:', filepath)
            _logger.error(traceback.format_exc())
        if a is not None:
            table.append(a)
    table = _concat_records(table)  # ak.Array
    if len(table["X_hit"]) == 0:
        raise RuntimeError(f'Zero entries loaded when reading files {filelist} with `load_range`={load_range}.')
    return table

