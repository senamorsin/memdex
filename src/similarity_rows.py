from functools import lru_cache
import numpy as np

def build_rows(desc):
    @lru_cache(maxsize=512)
    def row(i):
        scores=desc@desc[i]
        order=scores.argsort()
        ranks=np.empty(len(desc),dtype='uint8')
        ranks[order]=1+np.rint(np.arange(len(desc))*254/(len(desc)-1)).astype('uint8')
        return ranks.tobytes()

    return row
