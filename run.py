"""Launch from a source checkout: python run.py [--port 8000] [--preview]."""
from apex_predict.__main__ import main

if __name__ == "__main__":
    import sys
    main(["serve", *sys.argv[1:]])

