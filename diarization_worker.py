"""Isolated native sherpa-onnx recording inference."""
import sys
from pathlib import Path
import numpy as np
from media_evidence import _sherpa_diarize_native
from video_reader import write_json

if __name__=="__main__":
    samples,segmentation,embedding,count,result=sys.argv[1:]
    n=int(count)
    rows,info=_sherpa_diarize_native(np.load(samples,allow_pickle=False),
                                    Path(segmentation),Path(embedding),None if n<0 else n)
    write_json(Path(result),{"rows":rows,"info":info})
