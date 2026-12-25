from fastapi import Request


def pipeline(request: Request):
    return request.app.state.pipeline


def history(request: Request):
    return request.app.state.history
