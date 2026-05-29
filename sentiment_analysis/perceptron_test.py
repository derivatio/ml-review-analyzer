import pickle 
import project1 as p1


def load_perceptron_tests(filename='perceptron_tests.pkl'):
    """
    Loads the perceptron test data from a file.
    
    Args:
        filename: Name of the file to load the results from.
    
    Returns:
        A list of dictionaries containing the feature matrices, labels, and thetas.
    """
    with open(filename, 'rb') as f:
        results = pickle.load(f)
    return results

def test_perceptron_implementation(filename='perceptron_tests.pkl', T=10):
    """
    Tests another implementation of the perceptron algorithm using the stored test data.
    
    Args:
        filename: Name of the file to load the results from.
        T: Number of iterations for the perceptron algorithm.
    """
    results = load_perceptron_tests(filename)
    
    for test_num, result in enumerate(results):
        feature_matrix = result['feature_matrix']
        labels = result['labels']
        expected_theta = result['theta']
        expected_theta_0 = result['theta_0']
        
        theta, theta_0 = p1.perceptron(feature_matrix, labels, T)

        # Print test number
        print(f'Test {test_num + 1}')

        # Print thetas for debugging
        print('Expected theta:', expected_theta)
        print('Expected theta_0:', expected_theta_0)
        print('Computed theta:', theta)
        print('Computed theta_0:', theta_0)
        print()
if __name__ == '__main__':
    test_perceptron_implementation(T=10)