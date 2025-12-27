import numpy as np
from matplotlib import pyplot as plt

class Generator:

    def __init__(self, noise, fn, num_train, num_test, x_min, x_max, mask=None):

        self.plot_styles = {'TEST': {'linestyle':'--',
                                      'color':'blue',
                                      'label':'Actual function'},
                            'TRAIN': {'marker':'+',
                                     'color':'green',
                                     's':8,
                                     'label':'Training data'},
                            'PREDICT':{'linestyle':'--',
                                       'color':'orange',
                                       'label':'Predicted function'},
                            'ERROR':{'alpha':0.5,
                                     'color':'pink',
                                     'label':'Region of error'},
                            'ERROR_LINES':{'linestyle':'--',
                                           'color':'red'}}

        self.noise = noise
        self.fn = fn
        self.num_train = num_train
        self.num_test = num_test

        self.x_test = np.linspace(x_min, x_max, num_test)
        self.x_train = np.sort(np.random.uniform(x_min, x_max, self.num_train))

        if mask is not None:
            mask = (self.x_train < mask[0]) | (self.x_train > mask[1])
            self.x_train = self.x_train[mask]
            self.num_train = self.x_train.shape[0]

        self.y_test = self.fn(self.x_test)
        self.y_train = self.fn(self.x_train) + np.random.randn(self.num_train) * self.noise

    def get_train_data(self):
        return self.x_train, self.y_train
    
    def get_test_data(self):
        return self.x_test, self.y_test

    
    def plot(self, y_predict=None, y_error=None):

        plt.scatter(self.x_train, self.y_train, **self.plot_styles['TRAIN'])
        plt.plot(self.x_test, self.y_test, **self.plot_styles['TEST'])

        if y_predict is not None:
            plt.plot(self.x_test, y_predict, **self.plot_styles['PREDICT'])
        
        if y_error is not None:
            y_upper = y_predict + 1.97 * y_error
            y_lower = y_predict - 1.97 * y_error
            plt.plot(self.x_test, y_upper, **self.plot_styles['ERROR_LINES'])
            plt.plot(self.x_test, y_lower, **self.plot_styles['ERROR_LINES'])
            plt.fill_between(self.x_test, y_lower, y_upper, **self.plot_styles['ERROR'])
        
        plt.legend()
        plt.grid(True)
        plt.show()