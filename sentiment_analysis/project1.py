from string import punctuation, digits
import numpy as np
import random



#==============================================================================
#===  PART I  =================================================================
#==============================================================================



def get_order(n_samples):
    try:
        with open(str(n_samples) + '.txt') as fp:
            line = fp.readline()
            return list(map(int, line.split(',')))
    except FileNotFoundError:
        random.seed(1)
        indices = list(range(n_samples))
        random.shuffle(indices)
        return indices



def hinge_loss_single(feature_vector, label, theta, theta_0):
    """
    Finds the hinge loss on a single data point given specific classification
    parameters.

    Args:
        `feature_vector` - numpy array describing the given data point.
        `label` - float, the correct classification of the data
            point.
        `theta` - numpy array describing the linear classifier.
        `theta_0` - float representing the offset parameter.
    Returns:
        the hinge loss, as a float, associated with the given data point and
        parameters.
    """
    # Calculate wx + b
    prediction = np.dot(theta, feature_vector) + theta_0
    
    # Calculate hinge loss: max(0, 1 - y(wx + b))
    return max(0, 1 - label * prediction)



def hinge_loss_full(feature_matrix, labels, theta, theta_0):
    """
    Finds the hinge loss for given classification parameters averaged over a
    given dataset

    Args:
        `feature_matrix` - numpy matrix describing the given data. Each row
            represents a single data point.
        `labels` - numpy array where the kth element of the array is the
            correct classification of the kth row of the feature matrix.
        `theta` - numpy array describing the linear classifier.
        `theta_0` - real valued number representing the offset parameter.
    Returns:
        the hinge loss, as a float, associated with the given dataset and
        parameters.  This number should be the average hinge loss across all of
    """
    # Calculate predictions for all points: X * theta + theta_0
    predictions = np.dot(feature_matrix, theta) + theta_0
    
    # Calculate hinge loss for each point: max(0, 1 - y(wx + b))
    point_losses = np.maximum(0, 1 - labels * predictions)
    
    # Return average loss across all points
    return np.mean(point_losses)




def perceptron_single_step_update(
        feature_vector,
        label,
        current_theta,
        current_theta_0):
    """
    Updates the classification parameters `theta` and `theta_0` via a single
    step of the perceptron algorithm.  Returns new parameters rather than
    modifying in-place.

    Args:
        feature_vector - A numpy array describing a single data point.
        label - The correct classification of the feature vector.
        current_theta - The current theta being used by the perceptron
            algorithm before this update.
        current_theta_0 - The current theta_0 being used by the perceptron
            algorithm before this update.
    Returns a tuple containing two values:
        the updated feature-coefficient parameter `theta` as a numpy array
        the updated offset parameter `theta_0` as a floating point number
    """
    # Calculate prediction
    prediction = np.sign(np.dot(current_theta, feature_vector) + current_theta_0)
    
    # If prediction is incorrect or zero, update parameters
    if prediction * label <= 0:
        new_theta = current_theta + label * feature_vector
        new_theta_0 = current_theta_0 + label
    else:
        new_theta = current_theta
        new_theta_0 = current_theta_0
        
    return (new_theta, new_theta_0)



def perceptron(feature_matrix, labels, T):
    """
    Runs the full perceptron algorithm on a given set of data. Runs T
    iterations through the data set: we do not stop early.
    """
    nsamples = feature_matrix.shape[0]
    nfeatures = feature_matrix.shape[1]
    
    # Initialize theta and theta_0
    theta = np.zeros(nfeatures)
    theta_0 = 0.0
    
    for t in range(T):
        for i in get_order(nsamples):  # Use get_order for iteration order
            current_feature = feature_matrix[i]
            current_label = labels[i]
            
            theta, theta_0 = perceptron_single_step_update(
                current_feature, current_label, theta, theta_0)
    
    return theta, theta_0



def average_perceptron(feature_matrix, labels, T):
    """
    Runs the average perceptron algorithm on a given dataset.  Runs `T`
    iterations through the dataset (we do not stop early) and therefore
    averages over `T` many parameter values.

    NOTE: Please use the previously implemented functions when applicable.
    Do not copy paste code from previous parts.

    NOTE: It is more difficult to keep a running average than to sum and
    divide.

    Args:
        `feature_matrix` -  A numpy matrix describing the given data. Each row
            represents a single data point.
        `labels` - A numpy array where the kth element of the array is the
            correct classification of the kth row of the feature matrix.
        `T` - An integer indicating how many times the perceptron algorithm
            should iterate through the feature matrix.

    Returns a tuple containing two values:
        the average feature-coefficient parameter `theta` as a numpy array
            (averaged over T iterations through the feature matrix)
        the average offset parameter `theta_0` as a floating point number
            (averaged also over T iterations through the feature matrix).
    """
    nsamples = feature_matrix.shape[0]
    nfeatures = feature_matrix.shape[1]
    
    theta = np.zeros(nfeatures)
    theta_0 = 0.0
    
    theta_sum = np.zeros(nfeatures)
    theta_0_sum = 0.0
    
    for t in range(T):
        for i in get_order(nsamples):  # Use get_order instead of range
            current_feature = feature_matrix[i]
            current_label = labels[i]
            
            # Update theta and theta_0
            theta, theta_0 = perceptron_single_step_update(
                current_feature, current_label, theta, theta_0)
            
            # Update sums for averaging
            theta_sum += theta
            theta_0_sum += theta_0
    
    # Calculate averages (divide by total number of iterations)
    n_iterations = T * nsamples
    theta_avg = theta_sum / n_iterations
    theta_0_avg = theta_0_sum / n_iterations
    
    return (theta_avg, theta_0_avg)

def pegasos_single_step_update(
        feature_vector,
        label,
        L,
        eta,
        theta,
        theta_0):
    """
    Updates the classification parameters `theta` and `theta_0` via a single
    step of the Pegasos algorithm.
    """
    # Calculate prediction y(i)(θ·x(i) + θ₀)
    prediction = label * (np.dot(theta, feature_vector) + theta_0)
    
    # Update parameters based on prediction
    if prediction <= 1:
        # Update both theta and theta_0
        theta_new = (1 - eta * L) * theta + eta * label * feature_vector
        theta_0_new = theta_0 + eta * label
    else:
        # Only apply regularization to theta
        theta_new = (1 - eta * L) * theta
        theta_0_new = theta_0
    
    return (theta_new, theta_0_new)




def pegasos(feature_matrix, labels, T, L):
    """
    Runs the Pegasos algorithm on a given set of data.
    """
    nsamples = feature_matrix.shape[0]
    nfeatures = feature_matrix.shape[1]
    
    # Initialize theta and theta_0
    theta = np.zeros(nfeatures)
    theta_0 = 0.0
    
    counter = 0
    
    for t in range(T):
        for i in get_order(nsamples):
            counter += 1
            eta = 1.0 / np.sqrt(counter)
            
            current_feature = feature_matrix[i]
            current_label = labels[i]
            
            theta, theta_0 = pegasos_single_step_update(
                current_feature, current_label, L, eta, theta, theta_0)
    
    return theta, theta_0




#==============================================================================
#===  PART II  ================================================================
#==============================================================================



##  #pragma: coderesponse template
##  def decision_function(feature_vector, theta, theta_0):
##      return np.dot(theta, feature_vector) + theta_0
##  def classify_vector(feature_vector, theta, theta_0):
##      return 2*np.heaviside(decision_function(feature_vector, theta, theta_0), 0)-1
##  #pragma: coderesponse end



def classify(feature_matrix, theta, theta_0):
    """
    A classification function that uses given parameters to classify a set of
    data points.
    """
    # Calculate predictions for all points: X * theta + theta_0
    predictions = np.dot(feature_matrix, theta) + theta_0
    
    # Convert predictions to 1/-1 classifications
    # Where prediction > 0 -> 1, otherwise -> -1
    return np.where(predictions > 0, 1, -1)


def classifier_accuracy(
        classifier,
        train_feature_matrix,
        val_feature_matrix,
        train_labels,
        val_labels,
        **kwargs):
    """
    Trains a linear classifier and computes accuracy.
    """
    # Train the classifier
    theta, theta_0 = classifier(train_feature_matrix, train_labels, **kwargs)
    
    # Get predictions for training and validation sets
    train_predictions = classify(train_feature_matrix, theta, theta_0)
    val_predictions = classify(val_feature_matrix, theta, theta_0)
    
    # Calculate accuracies
    train_accuracy = np.mean(train_predictions == train_labels)
    val_accuracy = np.mean(val_predictions == val_labels)
    
    return (train_accuracy, val_accuracy)



def extract_words(text):
    """
    Helper function for `bag_of_words(...)`.
    Args:
        a string `text`.
    Returns:
        a list of lowercased words in the string, where punctuation and digits
        count as their own words.
    """
    # Add spaces around each punctuation mark and digit
    for c in punctuation + digits:
        text = text.replace(c, ' ' + c + ' ')
    
    # Convert to lowercase and split into words
    return text.lower().split()



def bag_of_words(texts, remove_stopword=False):
    """
    NOTE: feel free to change this code as guided by Section 3 (e.g. remove
    stopwords, add bigrams etc.)

    Args:
        `texts` - a list of natural language strings.
        `remove_stopword` - boolean indicating whether to remove stopwords
    Returns:
        a dictionary that maps each word appearing in `texts` to a unique
        integer `index`.
    """
    indices_by_word = {}  # maps word to unique index
    
    # Load stopwords from file if removal is requested
    stopwords = set()
    if remove_stopword:
        try:
            with open('stopwords.txt', 'r') as f:
                stopwords = set(f.read().strip().split('\n'))
        except FileNotFoundError:
            print("Warning: stopwords.txt not found")
    
    for text in texts:
        word_list = extract_words(text)
        for word in word_list:
            if word in indices_by_word:
                continue
            if remove_stopword and word in stopwords:
                continue
            indices_by_word[word] = len(indices_by_word)

    return indices_by_word



def extract_bow_feature_vectors(reviews, indices_by_word, binarize=True):
    """
    Args:
        `reviews` - a list of natural language strings
        `indices_by_word` - a dictionary of uniquely-indexed words.
    Returns:
        a matrix representing each review via bag-of-words features.
    """
    feature_matrix = np.zeros([len(reviews), len(indices_by_word)], dtype=np.float64)
    for i, text in enumerate(reviews):
        word_list = extract_words(text)
        for word in word_list:
            if word not in indices_by_word: continue
            feature_matrix[i, indices_by_word[word]] += 1
    
    if binarize:
        # Convert counts to binary (0/1) features
        feature_matrix = np.where(feature_matrix > 0, 1, 0)
    
    return feature_matrix



def accuracy(preds, targets):
    """
    Given length-N vectors containing predicted and target labels,
    returns the fraction of predictions that are correct.
    """
    return (preds == targets).mean()
