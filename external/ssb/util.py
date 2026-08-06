import argparse
import os


class cd:
    """Context manager for changing the current working directory"""

    def __init__(self, newPath):
        self.newPath = os.path.expanduser(newPath)

    def __enter__(self):
        self.savedPath = os.getcwd()
        os.chdir(self.newPath)

    def __exit__(self, etype, value, traceback):
        os.chdir(self.savedPath)


def gen_data(scale_factor):
    path = os.path.dirname(os.path.abspath(__file__)) + '/dbgen/'
    with cd(path):
        os.system('rm -f *.tbl')
        os.system('./dbgen -vf -s %d -T a' % scale_factor)
        os.system('chmod 644 *.tbl')
        os.system('mkdir -p ../data/s%d' % scale_factor)
        os.system('mv *.tbl ../data/s%d/' % scale_factor)


def transform(scale_factor):
    path = os.path.dirname(os.path.abspath(__file__)) + '/gpudb/'
    ip = '../data/s%d' % scale_factor
    op = '../data/s%d_columnar' % scale_factor
    with cd(path):
        os.system('mkdir -p %s' % op)
        os.system('python3 convert.py ../data/s%d/' % scale_factor)
        os.system(
            '../../../build/external/ssb/gpudb/src/gpuDBLoaderM --lineorder %s/lineorder.tbl --ddate %s/date.tbl --customer %s/customer.tbl.p --supplier %s/supplier.tbl.p --part %s/part.tbl.p --datadir %s' % (
                ip, ip, ip, ip, ip, op))


def sort(scale_factor):
    path = os.path.dirname(os.path.abspath(__file__)) + '/gpudb/'
    ip = '../data/s%d/' % scale_factor
    op = '../data/s%d_columnar_sorted/' % scale_factor
    with cd(path):
        os.system('mkdir -p %s' % op)
        os.system('python3 sort.py ../data/s%d/' % scale_factor)
        os.system(
            '../../../build/external/ssb/gpudb/src/gpuDBLoaderM --lineorder %s/lineorder.tbl.s --ddate %s/date.tbl --customer %s/customer.tbl.p --supplier %s/supplier.tbl.p --part %s/part.tbl.p --datadir %s' % (
                ip, ip, ip, ip, ip, op))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='data gen')
    parser.add_argument('action', type=str, choices=['gen', 'transform', 'sort'])
    parser.add_argument('scale_factor', type=int)
    args = parser.parse_args()

    if args.action == 'gen':
        gen_data(args.scale_factor)
    elif args.action == 'transform':
        transform(args.scale_factor)
    elif args.action == 'sort':
        sort(args.scale_factor)
