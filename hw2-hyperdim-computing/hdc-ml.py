from torchvision.datasets import MNIST
from torch.utils.data import Subset
import tqdm
import torch.utils
from hdc import *
import itertools
import PIL

MAX = 26


class MNISTClassifier:

    def __init__(self):
        self.classifier = HDItemMem()
        # atomic hypervectors for the two pixel colors
        self.colors = HDCodebook("colors")
        self.colors.add(0)
        self.colors.add(1)
        # atomic location hypervector, permuted by i*MAX+j to get each coordinate (cached)
        self.location = HDC.rand_vec()
        self.coords = {}
        for i, j in itertools.product(range(MAX), range(MAX)):
            self.coords[(i, j)] = HDC.permute(self.location, i * MAX + j)

    def encode_coord(self, i, j):
        # permute the location hypervector by the position of the pixel (i*n+j) to get a unique hypervector for each pixel in the image
        return self.coords[(i, j)]

    def encode_pixel(self, i, j, v):
        # bind the coordinate with the color: P(i,j) = C(i,j) xor color
        return HDC.bind(self.encode_coord(i, j), self.colors.get(v))

    def encode_image(self, image):
        pixel_hvs = []
        for i, j in itertools.product(range(MAX), range(MAX)):
            v = image.getpixel((i, j))
            # map to {0, 1}
            v = 1 if v > 0 else 0
            pixel_hvs.append(self.encode_pixel(i, j, v))
        # bundle the pixels
        return HDC.bundle(pixel_hvs)

    def decode_pixel(self, image_hypervec, i, j):
        # unbind the coordinate (C(i,j) xor image ~= color) and pick the closer color
        color_hv = HDC.bind(image_hypervec, self.encode_coord(i, j))
        v = self.colors.wta(color_hv)
        return 255 if v == 1 else 0

    def decode_image(self, image_hypervec):
        im = PIL.Image.new(mode="1", size=(MAX, MAX))
        for i, j in list(itertools.product(range(MAX), range(MAX))):
            v = self.decode_pixel(image_hypervec, i, j)
            im.putpixel((i, j), v)
        return im

    def train(self, train_data):
        # bundle the input hypervectors corresponding to each number
        # collect all images of a label first, then bundle them at once
        label_hvs = {}
        for image, label in tqdm.tqdm(list(train_data)):
            label_hvs.setdefault(label, []).append(self.encode_image(image))
        for label, hvs in label_hvs.items():
            self.classifier.add(label, HDC.bundle(hvs))

    def classify(self, image):
        image_hv = self.encode_image(image)
        label = self.classifier.wta(image_hv)
        dist = HDC.dist(image_hv, self.classifier.get(label))
        return label, dist

    def build_gen_model(self, train_data):
        self.gen_model = {}
        # use average instead of bundling
        # store the averaged hypervector for each label into the self.gen_model dict
        label_hvs = {}
        for image, label in tqdm.tqdm(list(train_data)):
            label_hvs.setdefault(label, []).append(self.encode_image(image))
        for label, hvs in label_hvs.items():
            # probability that each bit is 1 among the images with this label
            self.gen_model[label] = np.mean(hvs, axis=0)

    def generate(self, cat, trials=10):
        gen_hv = self.gen_model[cat]
        # sample <trials> binary HVs from the probability vector (bit is 1 with probability gen_hv),
        # bundle them to average, then decode the result into an image
        samples = []
        for _ in range(trials):
            samples.append((np.random.random(len(gen_hv)) < gen_hv).astype(np.uint8))
        return self.decode_image(HDC.bundle(samples))


def initialize(N=1000):
    alldata = MNIST(root='data', train=True, download=True)
    dataset = list(map(lambda datum: (datum[0].convert("1"), datum[1]),  \
                Subset(alldata, range(N))))

    train_data, test_data = torch.utils.data.random_split(dataset, [0.6, 0.4])
    HDC.SIZE = 10000
    classifier = MNISTClassifier()
    return train_data, test_data, classifier


def test_encoding():
    train_data, test_data, classifier = initialize()
    image0, _ = train_data[0]
    hv_image0 = classifier.encode_image(image0)
    result = classifier.decode_image(hv_image0)
    image0.save("sample0.png")
    result.save("sample0_rec.png")


def test_classifier():
    train_data, test_data, classifier = initialize(2000)

    print("======= training classifier =====")
    classifier.train(train_data)

    print("======= testing classifier =====")
    correct, count = 0, 0
    for image, category in (pbar := tqdm.tqdm(test_data)):
        cat, dist = classifier.classify(image)
        if cat == category:
            correct += 1
        count += 1

        pbar.set_description("accuracy=%f" % (float(correct)/count))

    print("ACCURACY: %f" % (float(correct)/count))

def evaluate(classifier, test_data):
    correct = 0
    for image, category in test_data:
        cat, dist = classifier.classify(image)
        if cat == category:
            correct += 1
    return float(correct) / len(test_data)


def test_size_sweep(sizes=(10000, 5000, 3000, 2000, 1500, 1000, 800, 500), runs=10):
    # accuracy varies a lot between runs, so average over <runs> runs for each size
    # each run uses a new random train/test split and new atomic hypervectors
    results = {}
    for size in sizes:
        accs = []
        for _ in tqdm.tqdm(range(runs), desc="SIZE=%d" % size):
            train_data, test_data, _ = initialize(2000)
            HDC.SIZE = size
            classifier = MNISTClassifier()
            classifier.train(train_data)
            accs.append(evaluate(classifier, test_data))
        results[size] = (np.mean(accs), np.std(accs))
        print("SIZE=%d: accuracy = %.4f +/- %.4f" % (size, results[size][0], results[size][1]))
    HDC.SIZE = 10000
    return results


def test_ber_sweep(bers=(0.0, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5), runs=10):
    # bit flips are only applied during inference: train without errors, then set the
    # item memory's bit flip probability before classifying the test set
    accs = {ber: [] for ber in bers}
    for _ in tqdm.tqdm(range(runs), desc="runs"):
        train_data, test_data, classifier = initialize(2000)
        classifier.train(train_data)
        # encode the test images once and reuse them for every error rate
        test_hvs = [(classifier.encode_image(image), category) for image, category in test_data]
        for ber in bers:
            classifier.classifier.ber = ber
            correct = sum(classifier.classifier.wta(hv) == category for hv, category in test_hvs)
            accs[ber].append(float(correct) / len(test_hvs))

    results = {}
    for ber in bers:
        results[ber] = (np.mean(accs[ber]), np.std(accs[ber]))
        print("ber=%.2f: accuracy = %.4f +/- %.4f" % (ber, results[ber][0], results[ber][1]))
    return results


def test_generative_model():
    train_data, test_data, classifier = initialize(1000)
    print("======= building generative model =====")
    classifier.build_gen_model(train_data)

    print("======= generate images =====")
    while True:
        cat = random.randint(0, 9)
        img = classifier.generate(cat)
        print("generated image for class %d" % cat)
        img.save("generated.png")
        input("press any key to generate new image..")


if __name__ == '__main__':
    test_encoding()
    test_classifier()
    test_generative_model()
