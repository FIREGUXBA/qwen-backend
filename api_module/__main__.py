import uvicorn

from .config import load_config


def main() -> None:
    cfg = load_config()
    uvicorn.run("api_module.app:app", host=cfg["host"], port=int(cfg["port"]))


if __name__ == "__main__":
    main()
