import argparse
import yaml

def main(btrblocks_root: str):
  with open("./scripts/public_bi/tables.txt", "r") as f:
    table_names = [line.strip() for line in f.readlines()]

  for table_name in table_names:
    print(f"Processing table: {table_name}")
    table_kind, table_idx = table_name.split('_')
    schema_path = f"{btrblocks_root}/tools/datasets/formatted/{table_kind}/{table_idx}/{table_name}.yaml"
    with open(schema_path, "r") as f:
      schema = yaml.safe_load(f)
    columns = schema['columns']
    integer_columns_path = f"./scripts/public_bi/integer_columns/{table_name}.txt"
    with open(integer_columns_path, "w") as f:
      for i, col in enumerate(columns):
        if col['type'] == 'integer':
          print(f"Table {table_name}, column {i}: {col['name']} is integer.")
          f.write(f"{i}\n")

if __name__ == "__main__":
  parser = argparse.ArgumentParser(description="Filter integer columns from table schemas.")
  parser.add_argument("btrblocks_root", type=str, help="Path to the root directory of BtrBlocks.")

  args = parser.parse_args()
  btrblocks_root = args.btrblocks_root

  main(btrblocks_root)
