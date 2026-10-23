import string
import random
import operator
import numpy as np
import tqdm
import matplotlib.pyplot as plt


class HDC:
    SIZE = 10000

    @classmethod
    def rand_vec(cls):
        return np.random.randint(0, 2, size=cls.SIZE, dtype=np.uint8)

    @classmethod
    def dist(cls, x1, x2):
        return np.count_nonzero(np.bitwise_xor(x1, x2)) / cls.SIZE

    @classmethod
    def bind(cls, x1, x2):
        return np.bitwise_xor(x1, x2)

    @classmethod
    def bind_all(cls, xs):
        return np.bitwise_xor.reduce(np.asarray(xs), axis=0)

    @classmethod
    def bundle(cls, xs):
        xs = np.asarray(xs)
        n = xs.shape[0]
        twice_ones = 2 * np.sum(xs, axis=0, dtype=np.int64)
        result = (twice_ones > n).astype(np.uint8)
        ties = twice_ones == n
        result[ties] = np.random.randint(0, 2, size=np.count_nonzero(ties), dtype=np.uint8)
        return result

    @classmethod
    def permute(cls, x, i):
        return np.roll(x, i)

    @classmethod
    def apply_bit_flips(cls, x, p=0.0):
        flips = (np.random.random(len(x)) < p).astype(np.uint8)
        return np.bitwise_xor(x, flips)


class HDItemMem:

    def __init__(self, name=None) -> None:
        self.name = name
        self.item_mem = {}
        # per-bit bit flip probabilities for the Hamming distance
        self.ber = 0.0

    def add(self, key, hv):
        assert (hv is not None)
        self.item_mem[key] = hv

    def get(self, key):
        return self.item_mem[key]

    def has(self, key):
        return key in self.item_mem

    def distance(self, query):
        dists = []
        for hv in self.all_hvs():
            if self.ber > 0.0:
                hv = HDC.apply_bit_flips(hv, self.ber)
            dists.append(HDC.dist(query, hv))
        return np.array(dists)

    def all_keys(self):
        return list(self.item_mem.keys())

    def all_hvs(self):
        return list(self.item_mem.values())

    def wta(self, query):
        dists = self.distance(query)
        return self.all_keys()[np.argmin(dists)]

    def matches(self, query, threshold=0.49):
        dists = self.distance(query)
        return [key for key, d in zip(self.all_keys(), dists) if d < threshold]


# a codebook is simply an item memory that always creates a random hypervector
# when a key is added.
class HDCodebook(HDItemMem):

    def __init__(self, name=None):
        HDItemMem.__init__(self, name)

    def add(self, key):
        self.item_mem[key] = HDC.rand_vec()


def make_letter_hvs():
    # generate random bitstreams (Hypervectors) for a~z
    letter_cb = HDCodebook("letters")
    for letter in string.ascii_lowercase:
        letter_cb.add(letter)
    return letter_cb


def make_word(letter_codebook, word):
    # permute each letter and then bundle them together (order matters)
    letter_hvs = []
    for position, letter in enumerate(word):
        letter_hv = letter_codebook.get(letter)
        letter_hvs.append(HDC.permute(letter_hv, position))
        # letter_hvs.append(letter_hv)
    return HDC.bundle(letter_hvs)


def monte_carlo(fxn, trials):
    results = list(map(lambda i: fxn(), tqdm.tqdm(range(trials))))
    return results


def plot_dist_distributions(key1, dist1, key2, dist2):
    plt.hist(dist1,
            alpha=0.75,
            label=key1)

    plt.hist(dist2,
            alpha=0.75,
            label=key2)

    plt.legend(loc='upper right')
    plt.title('Distance distribution for Two Words')
    plt.show()
    plt.clf()


def study_distributions():
    def gen_codebook_and_words(w1, w2, prob_error=0.0):
        letter_cb = make_letter_hvs()
        hv1 = make_word(letter_cb, w1)
        hv2 = make_word(letter_cb, w2)
        hv1 = HDC.apply_bit_flips(hv1, prob_error)
        return HDC.dist(hv1, hv2)

    trials = 1000
    # d1 = monte_carlo(lambda: gen_codebook_and_words("fox", "box"), trials)
    # d2 = monte_carlo(lambda: gen_codebook_and_words("fox", "car"), trials)
    # plot_dist_distributions("box", d1, "car", d2)

    # for perr in [0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45]:
    perr = 0.1
    d1 = monte_carlo(lambda: gen_codebook_and_words("fox", "box", prob_error=perr), trials)
    d2 = monte_carlo(lambda: gen_codebook_and_words("fox", "car", prob_error=perr), trials)
    plot_dist_distributions("box", d1, "car", d2)


if __name__ == '__main__':
    HDC.SIZE = 10000

    letter_cb = make_letter_hvs()
    hv1 = make_word(letter_cb, "fox")
    hv2 = make_word(letter_cb, "box")
    hv3 = make_word(letter_cb, "xfo")
    hv4 = make_word(letter_cb, "car")

    print(HDC.dist(hv1, hv2))
    print(HDC.dist(hv1, hv3))
    print(HDC.dist(hv1, hv4))

    study_distributions()
