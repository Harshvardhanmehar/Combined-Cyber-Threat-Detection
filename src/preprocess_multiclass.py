
from pathlib import Path
import pandas as pd

# Project paths
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data" / "nsl-kdd"
OUTPUT_DIR = DATA_DIR

TRAIN_FILE = DATA_DIR / "KDDTrain+.txt"
TEST_FILE = DATA_DIR / "KDDTest+.txt"

# NSL-KDD has 41 features + attack label + difficulty
COLUMNS = [
    "duration", "protocol_type", "service", "flag",
    "src_bytes", "dst_bytes", "land", "wrong_fragment",
    "urgent", "hot", "num_failed_logins", "logged_in",
    "num_compromised", "root_shell", "su_attempted",
    "num_root", "num_file_creations", "num_shells",
    "num_access_files", "num_outbound_cmds",
    "is_host_login", "is_guest_login", "count",
    "srv_count", "serror_rate", "srv_serror_rate",
    "rerror_rate", "srv_rerror_rate", "same_srv_rate",
    "diff_srv_rate", "srv_diff_host_rate",
    "dst_host_count", "dst_host_srv_count",
    "dst_host_same_srv_rate", "dst_host_diff_srv_rate",
    "dst_host_same_src_port_rate",
    "dst_host_srv_diff_host_rate",
    "dst_host_serror_rate",
    "dst_host_srv_serror_rate",
    "dst_host_rerror_rate",
    "dst_host_srv_rerror_rate",
    "attack_name", "difficulty"
]

# Standard NSL-KDD attack groups
ATTACK_GROUPS = {
    "normal": "Normal",

    # DoS attacks
    "back": "DoS",
    "land": "DoS",
    "neptune": "DoS",
    "pod": "DoS",
    "smurf": "DoS",
    "teardrop": "DoS",
    "mailbomb": "DoS",
    "apache2": "DoS",
    "processtable": "DoS",
    "udpstorm": "DoS",
    "worm": "DoS",

    # Probe attacks
    "satan": "Probe",
    "ipsweep": "Probe",
    "nmap": "Probe",
    "portsweep": "Probe",
    "mscan": "Probe",
    "saint": "Probe",

    # R2L attacks
    "guess_passwd": "R2L",
    "ftp_write": "R2L",
    "imap": "R2L",
    "phf": "R2L",
    "multihop": "R2L",
    "warezmaster": "R2L",
    "warezclient": "R2L",
    "spy": "R2L",
    "xlock": "R2L",
    "xsnoop": "R2L",
    "snmpguess": "R2L",
    "snmpgetattack": "R2L",
    "httptunnel": "R2L",
    "sendmail": "R2L",
    "named": "R2L",
    "ps": "R2L",

    # U2R attacks
    "buffer_overflow": "U2R",
    "loadmodule": "U2R",
    "rootkit": "U2R",
    "perl": "U2R",
    "sqlattack": "U2R",
    "xterm": "U2R",
}


def load_dataset(file_path):
    if not file_path.exists():
        raise FileNotFoundError(f"Dataset not found: {file_path}")

    df = pd.read_csv(file_path, header=None, names=COLUMNS)

    df["attack_name"] = df["attack_name"].astype(str).str.strip().str.lower()

    # Convert original attack names into five categories
    df["attack_category"] = df["attack_name"].map(ATTACK_GROUPS)

    if df["attack_category"].isna().any():
        unknown = df.loc[
            df["attack_category"].isna(), "attack_name"
        ].unique()

        raise ValueError(f"Unknown attack names found: {unknown}")

    # Remove difficulty column; keep original attack name for reporting
    df = df.drop(columns=["difficulty"])

    return df


def main():
    print("Loading original NSL-KDD datasets...")

    train_df = load_dataset(TRAIN_FILE)
    test_df = load_dataset(TEST_FILE)

    train_output = OUTPUT_DIR / "KDDTrain_multiclass.csv"
    test_output = OUTPUT_DIR / "KDDTest_multiclass.csv"

    train_df.to_csv(train_output, index=False)
    test_df.to_csv(test_output, index=False)

    print("\nTRAIN DATASET")
    print("Shape:", train_df.shape)
    print(train_df["attack_category"].value_counts())

    print("\nTEST DATASET")
    print("Shape:", test_df.shape)
    print(test_df["attack_category"].value_counts())

    print("\nOriginal attack names:", 
          train_df["attack_name"].nunique())

    print("\nSaved files:")
    print(train_output)
    print(test_output)

    print("\nMulticlass preprocessing completed successfully!")


if __name__ == "__main__":
    main()
