from hdc import *
import csv


class HDDatabase:

    def __init__(self):
        self.db = HDItemMem("db")
        # first implement the codebook (define the hypervector for each field-value)
        # for values, define the HVs for min/max
        # every distinct field name and every distinct string value gets an atomic hypervector
        self.field_cb = HDCodebook("fields")
        self.string_cb = HDCodebook("strings")
        # per-field item memories of the values seen in that field, used to restrict decoding
        self.field_values = {}

    def encode_field(self, field):
        if not self.field_cb.has(field):
            self.field_cb.add(field)
            self.field_values[field] = HDItemMem(field)
        return self.field_cb.get(field)

    def encode_string(self, value):
        # look up the atomic hypervector for the string, creating one if it's new
        if not self.string_cb.has(value):
            self.string_cb.add(value)
        return self.string_cb.get(value)

    def decode_string(self, hypervec):
        return self.string_cb.wta(hypervec)

    def encode_row(self, fields):
        # bundle together the hypervectors for each field-value pair
        # row = bundle_i(F_i xor V_i)
        pairs = []
        for field, value in fields.items():
            field_hv = self.encode_field(field)
            value_hv = self.encode_string(value)
            self.field_values[field].add(value, value_hv)
            pairs.append(HDC.bind(field_hv, value_hv))
        return HDC.bundle(pairs)

    def decode_row(self, hypervec):
        # unbind each field (F xor row ~= V) and look up the closest value seen in that field
        fields = {}
        for field in self.field_cb.all_keys():
            value_hv = HDC.bind(hypervec, self.field_cb.get(field))
            fields[field] = self.field_values[field].wta(value_hv)
        return fields

    def add_row(self, primary_key, fields):
        # call encode_row and add the encoded hypervector into database
        # key: Digimon name
        # value: the hypervector
        self.db.add(primary_key, self.encode_row(fields))

    def get_row(self, key):
        return self.decode_row(self.db.get(key))

    def get_value(self, key, field):
        value_hv = HDC.bind(self.db.get(key), self.field_cb.get(field))
        return self.field_values[field].wta(value_hv)

    def get_matches(self, field_value_dict, threshold=0.4):
        # a row matches if it is close to every queried field-value pair
        # the reported distance is the largest distance over the pairs
        result = None
        for field, value in field_value_dict.items():
            if not self.field_cb.has(field) or not self.string_cb.has(value):
                return {}
            pair_hv = HDC.bind(self.field_cb.get(field), self.string_cb.get(value))
            matched = {}
            for key in self.db.matches(pair_hv, threshold):
                if result is None or key in result:
                    dist = HDC.dist(pair_hv, self.db.get(key))
                    matched[key] = dist if result is None else max(result[key], dist)
            result = matched
        return result

    def get_analogy(self, target_key, other_key, target_value):
        # use the target row to find out which field the target_value belongs to
        # (row xor V ~= F), then get the value of that field in other_key's row
        field_hv = HDC.bind(self.db.get(target_key), self.string_cb.get(target_value))
        field = self.field_cb.wta(field_hv)
        value_hv = HDC.bind(self.db.get(other_key), self.field_cb.get(field))
        value = self.field_values[field].wta(value_hv)
        return value, HDC.dist(value_hv, self.string_cb.get(value))


def load_json():
    data = {}
    with open("digimon.csv", "r") as csvf:
        csvReader = csv.DictReader(csvf)
        for rows in csvReader:
            key = rows['Digimon']
            data[key] = rows
    return data


def build_database(data):
    HDC.SIZE = 10000
    db = HDDatabase()

    for key, fields in data.items():
        db.add_row(key, fields)

    return db


def summarize_result(data, result, summary_fn):
    print("---- # matches = %d ----" % len(list(result.keys())))
    for digi, distance in result.items():
        print("%f] %s: %s" % (distance, digi, summary_fn(data[digi])))


def digimon_basic_queries(data, db):

    print("===== virus-plant query =====")
    thr = 0.4
    digis = db.get_matches({"Type": "Virus", "Attribute": "Plant"}, threshold=thr)
    summarize_result(data, digis, lambda row: "true match" if row["Type"] == "Virus" and row["Attribute"] == "Plant" else "false positive")

    print("===== champion query =====")
    thr = 0.4
    digis = db.get_matches({"Stage": "Champion"}, threshold=thr)
    summarize_result(data, digis, lambda row: "true match" if row["Stage"] == "Champion" else "false positive")


def digimon_test_encoding(data, db):
    strn = "tester"
    hv_test = db.encode_string(strn)
    rec_strn = db.decode_string(hv_test)
    print("original=%s" % strn)
    print("recovered=%s" % rec_strn)
    print("---")

    row = data["Wormmon"]
    hvect = db.encode_row(row)
    rec_row = db.decode_row(hvect)
    print("original=%s" % str(row))
    print("recovered=%s" % str(rec_row))
    print("---")


def digimon_value_queries(data, db):
    value = db.get_value("Lotosmon", "Stage")
    print("Lotosmon.Stage = %s" % value)

    targ_row = db.get_row("Lotosmon")
    print("Lotosmon" + str(targ_row))


def analogy_query(data, db):
    # Lotosmon is to Data as Imperialdramon PM is to <what field>

    targ_row = db.get_row("Lotosmon")
    other_row = db.get_row("Imperialdramon PM")
    print("Lotosmon has a a field with a Data value, what is the equivalent value in Imperialdramon PM's entry")
    value, dist = db.get_analogy(target_key="Lotosmon", other_key="Imperialdramon PM", target_value="Data")
    print("Lotosmon" + str(targ_row))
    print("Imperialdramon PM" + str(other_row))
    print("------")
    print("value: %s (dist=%f)" % (value, dist))
    print("expected result: Vaccine, the type of Imperialdramon PM")
    print("")


if __name__ == '__main__':
    data = load_json()
    db = build_database(data)
    digimon_test_encoding(data, db)
    digimon_basic_queries(data, db)
    digimon_value_queries(data, db)
    digimon_test_encoding(data, db)
    analogy_query(data, db)
