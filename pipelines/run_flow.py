# CLI entrypoint for the pipeline.

from pipelines.flow import marketpulse_run


def main() -> None:
    result = marketpulse_run()
    print("Run complete.")
    print(result)


if __name__ == "__main__":
    main()
