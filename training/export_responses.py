"""Export boundary responses from a local SDF state dictionary. Private input stays local."""
import io
import json
import sys
import zipfile
import argparse
from itertools import groupby
from pathlib import Path

import torch
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from curing.search import make_sdf_model, normalized, LOW, HIGH


@torch.inference_mode()
def export(data, checkpoint, output):
    # Use a tensor-only state dictionary supplied by the trainer.
    net = make_sdf_model()
    net.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
    net.eval()
    with zipfile.ZipFile(data/"D6_inference.zip") as source, zipfile.ZipFile(
        output,"x",zipfile.ZIP_DEFLATED,compresslevel=2
    ) as archive:
        def write(name, values):
            stream=io.BytesIO()
            np.save(stream,values,allow_pickle=False)
            archive.writestr("responses/"+name+".npy",stream.getvalue())

        def emit(name,x,parts):
            assert x.shape==(1024,4)
            assert np.all((x[:,2:]>=LOW)&(x[:,2:]<=HIGH))
            batches=torch.tensor(normalized(x)).split(parts)
            values=torch.cat([net(b) for batch in batches for b in batch.split(256)]).numpy()
            assert np.isfinite(values).all()
            write(name,values)

        torch.set_num_threads(2)
        for geom in ("channel2","diamond","gyroid"):
            base="source/D6_raw/stage2/"+geom+"/"
            record=json.loads(source.read(base+"search.json"))
            parts=[record["proposal_calls"]]+[
                16*len(list(rows)) for _,rows in groupby(record["history"],lambda r:r["stage"])
            ]
            emit(geom,np.load(io.BytesIO(source.read(base+"sdf_inputs.npy"))),parts)
        torch.set_num_threads(3)
        source_path="source/D6_raw/benchmark/paired_inputs.npz"
        with np.load(io.BytesIO(source.read(source_path))) as arrays:
            for key in arrays.files:
                if key.startswith("aggregate"):
                    emit(key,arrays[key],[128]*8)
                elif key.startswith("joint"):
                    emit(key,arrays[key],[128]*4+[64]+[128]*3+[16,48])
        # The independently trained proposal models and SDF are separate.
        with zipfile.ZipFile(data/"D6_responses.zip") as existing:
            key="responses/aggregate_proposals.npy"
            archive.writestr(key,existing.read(key))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data",type=Path,required=True)
    p.add_argument("--state-dict",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    args=p.parse_args()
    export(args.data,args.state_dict,args.output)

