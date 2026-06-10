
def main(argc:int, *argv:str) -> int:
    print("hello world")
    return 0

if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))