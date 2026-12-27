from typing import Annotated, Literal
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from . import graph, trace, training
from .parser import build

MAX_NODES = 200
app = FastAPI(title='GradientFlow')
app.add_middleware(CORSMiddleware, allow_origins=['http://localhost:5173'],
                   allow_methods=['*'], allow_headers=['*'])


class Request(BaseModel):
    expression: str = Field(min_length=1, max_length=200)
    variables: dict[str, float] = Field(default_factory=dict)


@app.post('/api/graph')
def compute(req: Request):
    try:
        root, names = build(req.expression, req.variables)
        g, order, ids = graph.extract(root, names)
        if len(order) > MAX_NODES:
            raise ValueError('Graph is too large')
        fwd = trace.forward(order, ids)
        bwd = trace.backward(root, order, ids)
    except (ValueError, ZeroDivisionError, OverflowError) as e:
        raise HTTPException(400, str(e))
    return {'graph': graph.serialize(root, names, g, order, ids),
            'forward': fwd, 'backward': bwd}


class NetworkConfig(BaseModel):
    nin: int = Field(2, ge=2, le=4)
    hidden: list[Annotated[int, Field(ge=1, le=16)]] = Field(min_length=1, max_length=2)
    nout: int = Field(1, ge=1, le=2)
    dataset: Literal['moons', 'circles'] = 'moons'


class TrainRequest(NetworkConfig):
    params: list[float] = Field(max_length=500)
    iteration: int = Field(0, ge=0)
    steps: int = Field(2, ge=1, le=10)
    lr: float = Field(0.2, gt=0, le=2)


@app.post('/api/nn')
def new_network(c: NetworkConfig):
    return training.snapshot(training.create(c.nin, c.hidden, c.nout, c.dataset))


@app.post('/api/nn/train')
def train_network(req: TrainRequest):
    try:
        s = training.create(req.nin, req.hidden, req.nout, req.dataset,
                            params=req.params, iteration=req.iteration)
        training.train(s, req.steps, req.lr)
        return training.snapshot(s)
    except (ValueError, OverflowError) as e:
        raise HTTPException(400, str(e))


from pathlib import Path
from fastapi.staticfiles import StaticFiles

STATIC = Path(__file__).resolve().parents[1] / 'static'
if STATIC.exists():
    app.mount('/', StaticFiles(directory=STATIC, html=True))
