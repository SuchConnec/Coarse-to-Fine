from pathlib import Path
import numpy as np

def cards(text):
    result=[]
    for line in text.splitlines():
        if line.startswith('/') or not result:
            result.append([line])
        else:
            result[-1].append(line)
    return result


def coordinates(deck):
    block=next(c for c in cards(deck.read_text()) if c[0]=='/NODE')
    return np.array([[float(line[10:30]),float(line[30:50])] for line in block[1:] if line.strip() and not line.startswith('#')])
def frame_table(path: Path):
    a=np.loadtxt(path,ndmin=2)
    if not np.isfinite(a).all():raise ValueError("nonfinite table entry")
    a=a[np.lexsort((a[:,2],a[:,1]))]
    times=np.unique(a[:,1]);nodes=np.unique(a[:,2]).astype(int)
    if len(a)!=len(times)*len(nodes):raise ValueError("incomplete time frames")
    b=a.reshape(len(times),len(nodes),-1)
    if not np.all(b[:,:,2]==nodes[None,:]):raise ValueError("duplicate or missing node")
    if not np.all(b[:,:,1]==times[:,None]):raise ValueError("inconsistent frame time")
    if len(times)<2 or not np.all(np.diff(times)>0):raise ValueError("invalid time axis")
    return times,nodes,b[:,:,3:]
def interp(times,values,query):
    out=np.empty((len(query),)+values.shape[1:],dtype=np.float64)
    flat=values.reshape(len(times),-1)
    for j in range(flat.shape[1]): out.reshape(len(query),-1)[:,j]=np.interp(query,times,flat[:,j])
    return out
def cumulative_integral(times: np.ndarray, values: np.ndarray, query: np.ndarray) -> np.ndarray:
    dt = np.diff(times)
    area = 0.5 * (values[:-1] + values[1:]) * dt[:, None, None]
    cumulative = np.concatenate([np.zeros_like(values[:1]), np.cumsum(area, axis=0)], axis=0)
    clipped = np.clip(query, times[0], times[-1])
    index = np.clip(np.searchsorted(times, clipped, side="right") - 1, 0, len(times) - 2)
    local = clipped - times[index]
    slope = (values[index + 1] - values[index]) / (times[index + 1] - times[index])[:, None, None]
    result = cumulative[index] + values[index] * local[:, None, None] + 0.5 * slope * local[:, None, None] ** 2
    before, after = query < times[0], query > times[-1]
    result[before] = values[0] * (query[before] - times[0])[:, None, None]
    result[after] = cumulative[-1] + values[-1] * (query[after] - times[-1])[:, None, None]
    return result
