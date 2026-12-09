"""Build data/hydraulic.duckdb from data/raw/hydraulic (UCI 447) and the golden cases."""

from groundtruth.hydraulic.data import build_db, connect


def main() -> None:
    for table, n in build_db().items():
        print(f"{table:9} {n:>9} rows")
    con = connect()
    print("\ncases (stable cycles) by split and kind:")
    print(con.sql("SELECT split, kind, count(*) n, count(DISTINCT label) label_sets "
                  "FROM cases GROUP BY ALL ORDER BY ALL"))
    print("severity coverage per split (every grade should appear on both sides):")
    print(con.sql("SELECT split, s, count(*) n FROM (SELECT split, unnest(severity) s FROM cases) "
                  "GROUP BY ALL ORDER BY s, split"))


if __name__ == "__main__":
    main()
