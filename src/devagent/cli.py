import argparse


def main(argv=None):
    # create the command-line parser
    parser = argparse.ArgumentParser(
        description="DevAgent - autonomous software engineering agent"
    )

    # define the task argument
    parser.add_argument(
        "task",
        nargs="?",
        help="the software engineering task"
    )

    args = parser.parse_args(argv)

    # display the received task
    if args.task:
        print(f"Task received: {args.task}")
    else:
        print("DevAgent is ready.")


if __name__ == "__main__":
    main()