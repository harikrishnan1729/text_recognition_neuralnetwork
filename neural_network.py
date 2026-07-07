import numpy as np
import idx2numpy, random
from tkinter import Tk, filedialog
from PIL import Image
import matplotlib.pyplot as plt

Tk().withdraw()  # Hide the main window
learning_rate = 0.001
# epochs = 20

#load one image
train_images = idx2numpy.convert_from_file("MNST/train-images.idx3-ubyte")
train_labels = idx2numpy.convert_from_file("MNST/train-labels.idx1-ubyte")

test_images = idx2numpy.convert_from_file("MNST/t10k-images.idx3-ubyte")
test_labels = idx2numpy.convert_from_file("MNST/t10k-labels.idx1-ubyte")

try:
    weights = np.load("weights.npy")
    bias = np.load("bias.npy")
    print("Loaded existing model.")
except FileNotFoundError:
    weights = np.random.randn(10, 784)
    bias = np.random.randn(10)
    print("Created new model.")


def relu(x):
    return np.maximum(0,x)
def softmax(x):
    exp_values = np.exp(x)
    return exp_values / np.sum(exp_values)
def cross_entropy(prediction, target):
    return -np.sum(target * np.log(prediction + 1e-10))
def one_hot(label):
    vector = np.zeros(10)
    vector[label] = 1
    return vector

''' testing '''
def test():
    ''' use when selecting locally from machine '''
    ''' only one weight matrix is implimented in current version so it will struggle with handwritings which are different from MNIST styles (based on training set)'''
    image_path = filedialog.askopenfilename(
        title="Select a handwritten digit",
        filetypes=[("Image Files", "*.png *.jpg *.jpeg *.bmp")]
    )

    test_image = Image.open(image_path)
    test_image = test_image.convert("L")
    test_image = test_image.resize((28,28))
    test_image = np.array(test_image)
    # test_image = 255-test_image
    plt.imshow(test_image, cmap="gray")
    plt.show()
    test_image = test_image.reshape(784)
    test_image = test_image/255.0


    ''' usage test dataset provided by mnist for testingg'''

    # x = random.randint(0,400)
    # plt.imshow(test_images[x], cmap="gray")
    # test_image = test_images[x].reshape(784) / 255.0
    

    output = np.dot(weights, test_image) + bias
    probabilities = softmax(output)

    prediction = np.argmax(probabilities)
    print("Prediction:", prediction)
    # print("Actual:", test_labels[x])
    print("Probabilities:", probabilities)
    confidence = probabilities[prediction] * 100
    print(f"confidence: {confidence:.2f}%")
    plt.show()

''' training '''
def train(epochs):
    global weights, bias
    for epoch in range(epochs):
        correct = 0
        total_loss = 0
        for i in range(len(train_images)):
            image = train_images[i].reshape(784) / 255.00
            

            output = np.dot(weights, image) + bias
            probabilities = softmax(output)

            target = one_hot(train_labels[i])
            loss = cross_entropy(probabilities, target)

            total_loss += loss

            gradient = probabilities - target
            weight_gradient = np.outer(gradient, image)
            # print(weight_gradient.shape)
            # print(probabilities)

            weights -= learning_rate * weight_gradient
            bias -= learning_rate * gradient
            prediction = np.argmax(probabilities)

            if prediction == train_labels[i]:
                correct += 1
        
        print(
            f"trial {epoch+1}, "
            f"Loss: {total_loss/60000:.4f}, "
            f"Accuracy: {correct/60000:.4f}"
        )
    np.save("weights.npy", weights)
    np.save("bias.npy", bias)

    print("model saved successfully")

test()
#train(30)
















