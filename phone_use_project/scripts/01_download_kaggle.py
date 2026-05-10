import argparse
import kagglehub


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset', default='sabahesaraki/kinetics-dataset')
    args = parser.parse_args()
    path = kagglehub.dataset_download(args.dataset)
    print('Path to dataset files:', path)


if __name__ == '__main__':
    main()
