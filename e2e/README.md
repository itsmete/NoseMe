# e2e: black-box API tests

Each session starts the API (`python -m noseme_api`, fake pipeline, free port, temporary data folder), talks
HTTP only and checks the answers against `docs/API.md` and `shared/contracts/`. Inputs are invented pictures.
`e2e` is not in the pytest `testpaths`, so name it:

```bash
uv run pytest e2e -q -m "not gpu and not assets"                                    # CPU, under a minute
NOSEME_E2E_PHOTOS=/path/to/flame-renders uv run pytest e2e -q -m "gpu and assets"   # real pipeline, GPU
```

The real run needs `assets/` and FLAME renders named by slot (`front.png`, `right45.png`, `left45.png`, ...).
