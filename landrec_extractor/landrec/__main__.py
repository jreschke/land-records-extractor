from .cli import main

if __name__ == "__main__":      # worker processes re-import this module; they must not re-run the command
    import faulthandler, signal
    faulthandler.register(signal.SIGUSR1, all_threads=True)   # `kill -USR1 <pid>` prints every thread's stack (README)
    main()
