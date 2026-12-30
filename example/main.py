import nematocyte

from src.run import Config

# This is the main entry point for the script.
# Meaning of the arguments to @nematocyte.main():
#     Config: The dataclass that defines which keys and values are valid in the
#         configuration. The function below receives an instance of it.
#     config_path: The path to the directory containing the yaml config files,
#         relative to this file.
#     options: How nematocyte behaves in this program. `logging={"stdout", "file"}`
#         sets up Python's `logging` module before the function below is called:
#         messages go to standard output and to `run.log` in the output directory
#         of the run. The level comes from the setting `run.log`, which is `info`
#         unless you change it, for example with `run.log=debug` on the command
#         line.
# There is no default config file: unless you name one on the command line, as in
# `python main.py +good_run`, all values come from the defaults in the `Config`
# class.


@nematocyte.main(
    Config,
    config_path="configs",
    options=nematocyte.Options(logging={"stdout", "file"}),
)
def main(config: Config) -> float:
    # `run_config` returns the config of this run as plain dicts, lists, strings
    # and numbers, which is what we want to send to the logger. It is exactly
    # what nematocyte saves in `.nematocyte/config.json` in the output directory.
    # `filter_config` leaves out `gpu`: which GPU a run used does not change its
    # result, so it is not worth logging. A nested key is written with dots, as in
    # `exclude=("gpu", "dm.root")`.
    config_for_logging = nematocyte.filter_config(
        nematocyte.run_config(), exclude=("gpu",)
    )

    # Finally, we call the `run` method of the `Config` object.
    return config.run(config_for_logging)


if __name__ == "__main__":
    main()
