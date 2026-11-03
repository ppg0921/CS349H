# HW2: Hyperdimensional Computing

## AI Disclosure
For each problem, I tell AI how to implement (ex: binding, bundling, distance calculation etc). Then I ask AI to implement the python for me. I also ask AI to insert the images in the last question for me. I also ask AI to check my answer for me.

## Part A: Hyperdimensional Computing

### Q1
I encode a word by permuting the hypervecotr each letter by its position and the bundle the permuted hypervectors together.

Absolute Distance:\
fox and box: 0.2548\
fox and xfo: 0.5047\
fox and car: 0.5103\
Actually a distance of ~0.5 means the two vectors have very low correlation.


Relative similarities:\
fox is closer to box compared to xfo and car. Which makes sense since fox and box shares 2 same letters in the same position. 

### Q2
Now for a word, we directly bundle the letters together without permutation.

Absolute Distancd:\
fox and box: 0.2518 \
fox and xfo: 0.0\
fox and car: 0.5085


Relative similarities:\
We can see that  now fox and xfo is the closest since they consist exactly the same letters 'x', 'f', and 'o'. fox and car are still dissimilar since they share no common letter. fox and box are still somewhat similar since they share the same two letter. 


### Q3
When perr=0.5, the two distributions (fox vs box and fox vs car) completely overlap. The distributions stay clearly separated up to about perr ~0.45. They start to overlap visibly around 0.45–0.47, and they're indistinguishable by about 0.48, becoming identical at 0.5.
When 2 distributions have a lot overlap, it means that fox and box has a similar distance compared to fox and car. So we can not tell the 2 vectors (box and car) apart just by measuring the distance of them to fox.

### Q4
At size=100, the distributions of the two hamming difference start to overlap at around distance=0.4. And as size decreases, the overlap increases. For size=5, the distributions are almost fully overlap.
## Part B: Item Memories

### Q1
hv = $\sum hv_{field}\odot hv_{value}$.\
(I first bind the value with the field, and then bundle different field-value paris together)\
I use a different hypervector for each distinct string, including numerical values. I didn't use level-encoding for numerical values because it would be harder to distinguish two very close numbers. I use two codebooks, one for fields, and the other for values. Each of them has their own atomic hypervectors. For the field codebook, the atomic hypervectors are the field name, while for value codebook, the atomic hypervectors are all possible values.

### Q2
For decoding, I first bind (XOR) the target field hypervector with the row hypervector. By doing this we can get something close to the target value + (other noise) since the field hv XORed by itself will be eliminated. Moreover, the hypervector (target value + (other noise)) should be close to the value, so by computing the distance between this hypervector to the atomic hypervectors in the value codebook, we can obtain the target value of that target field by winner-takes-all method. We can do this for every fields to obtain the corresponding value. To decode a string, I compute the Hamming distance between the hypervector and every atomic hypervector in the string codebook, and return the closest one using wta.

### Q3
For `get_value`, I first bind the row hv with the field hv (XOR). As stated in the previous question, we can obtain the hypervector (target value + (other noise)) by this operation. Then, I compute the distance of all hypervectors in the value codebook with this hypervector, and use the winner-take-all strategy to get the target value.

### Q4
For `get_matches`, I first bind each field-value pair in the dict. Then, I compute the distance of this binded hypervector with each hypervector in the database using the matches function. By doing this I can obtain the names of the rows within threshold. For initialization, when comparing the first field-value pair, all matches are kept. For later field-value pairs, only the matched rows that also match previous pairs are kept. \
The threshold value can go up to 0.48 without having false positive mathces. As the threshold goes lower, some of the matches are not found. threshold=0.4 starts to miss some rows in Champion.

### Q5
For `get_analogy`, I first get the hypervector corresponding to the target key. Then, I bind the hypervector with the hypervector of the target value. Since a value XORed with itself will be eliminated, we can obtain a hypervector like this: (target field + other noise). Then, I use winner-takes-all method to compare this hypervector with all hypervectors in the field codebook to obtain the target field. Then again, we can retrieve the hypervector corresponding to other key. Bind the hyper vector with target field can get us (other value + noise). Apply winner-take-all matching method on this hypervector to the value codebook can get us the other_value.

## Part C: Implementing an HDC Classifier

### Q1
Assume the pixel is at position (i, j), MAX=26. \
$hv_{pixel(i, j)} = hv_{0 \ or \ 1} \odot p_{(i*MAX+j)}(hv_{loc})$\
(here $\sum$ is bundling)\
(depending on the pixel value, the last term would be $hv_0$ or $hv_1$)\
I need atomic hypervectors for 0 and 1 respectively. Also an atomic hypervector for lication.

### Q2
I bundle the hypervectors for each pixel together.\
$hv_{image} = \sum hv_{0 \ or \ 1} \odot p_{(i*MAX+j)}(hv_{loc})$\
(here $\sum$ is bundling)\
$hv_0$: atomic hypervector for black.\
$hv_1$: atomic hypervector for white.\
$hv_{loc}$: atomic hypervector for location.\
$p_{k}(hv)$: permute hv by k.

### Q3
There is a high variance for accuracy under smaller SIZE. So for each SIZE we conduct 10 times of experiment to obtain the average accuracy under that SIZE.

SIZE = 10000: accuracy = 77.0%
SIZE = 5000: accuracy = 75.6%
SIZE = 3000: accuracy = 73.8%
SIZE = 2000: accuracy = 70.7%
SIZE = 1500: accuracy = 66.1%
SIZE = 1000: accuracy = 58.1%
SIZE = 800: accuracy = 57.1%
SIZE = 500: accuracy = 42.1%

As SIZE decreases, the accuracy also decreases. (Smaller SIZE means the noise from other bundling will be higher) The 5% accuracy loss happes at about SIZE=2000~3000.

### Q4

SIZE = 10000.\
error rate = 0: accuracy = 77.1%
error rate = 0.1: accuracy = 72.5%
error rate = 0.15: accuracy = 68.6%
error rate = 0.2: accuracy - 64.1%

As error rate increases, the accuracy drops. And the accuracy drops by more than 5% at error rate between 0.1 and 0.15.


### Q5
Images generated by the generative model:

<img src="https://lh3.googleusercontent.com/d/12AAJjtc93AgnoVcIiVsPYuQl1iiXPcZL" width="200">
<img src="https://lh3.googleusercontent.com/d/1h9PeLJml8nSs5ns8jYhdsiCMTRKBhC1y" width="200">
<img src="https://lh3.googleusercontent.com/d/17YqLQr09juHODrzFN8RR3jlzFcORT160" width="200">
<img src="https://lh3.googleusercontent.com/d/1lkAWvp9HFHTgMs3jKBuXVvOZ6lHqvQoj" width="200">
<img src="https://lh3.googleusercontent.com/d/1HUNWeOqqPa0ODn4lbs0j1olPRDEGIg84" width="200">
<img src="https://lh3.googleusercontent.com/d/1fHMGZJ5r7AivtkPuIYipw5XirBFw3uv7" width="200">
<img src="https://lh3.googleusercontent.com/d/1GxBn39jrj3zByp8a2lY8RmXTqokK_TAI" width="200">
