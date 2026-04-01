from math_operations import MathOperations as MO
from objects.parameters import Parameters
from objects.hyperparameters import Hyperparameters
from data_manager import DataManager
from datetime import datetime as Date
from typing import List, Tuple, Dict
from copy import deepcopy
import hashlib
import orjson
import os
import math

FOLDER_PATH = os.path.join(os.path.dirname(__file__), "../../models")

class Model:    
    #TODO add important parameters/constants to global config
    def __init__(self):
        self.id = None
        self.seed = None
        self.created_at = None
        self.dimensions = None
        self.path = None
        self.hyperparameter_variation = None
        self.variation_factor = None
        self.batch_size = None
        self.gradient_factor = None        
        self.shift_factor = None
        self.bias_spread = None
        self.parameters = None


    def __from_input(self, seed: str, batch_size: int, gradient_factor: float, 
        bias_spread: int, hyperparameter_variation: int, 
        variation_factor: float):
        time_now = Date.now().__str__()
        self.id = hashlib.md5(f"{"ITG"}+{time_now}".encode()).hexdigest()
        self.seed = seed
        self.created_at = time_now
        self.dimensions = None
        self.path = os.path.join(FOLDER_PATH, f"{self.id}.json")
        self.hyperparameter_variation = hyperparameter_variation 
        self.variation_factor = variation_factor
        self.batch_size = batch_size
        self.gradient_factor = gradient_factor 
        self.bias_spread = bias_spread
        self.parameters = None
        return self

    def __set(self, input_dimension: int, output_dimension: int, inner_layer_count: int, inner_layer_size: int, hyperparameters: Hyperparameters):
        if len(hyperparameters.keys) > 4:
            dimensions = [inner_layer_size for _ in range(int(hyperparameters.keys[-1]) + 1)]
            dimensions.insert(0, input_dimension)
            dimensions.append(output_dimension)
        else: 
            dimensions = [inner_layer_size for _ in range(inner_layer_count)]
            dimensions.insert(0, input_dimension)
            dimensions.append(output_dimension)
        self.dimensions = dimensions
        self.parameters = Parameters.from_dimensions(dimensions, False, self.bias_spread, self.seed)
        
    def fit(data: tuple, input_dimension: int, output_dimension: int, seed: str = "0",
        batch_size: int = 1000, gradient_factor: float = 0.9, bias_spread: int = 10, 
        inner_layer_count: int = 2, inner_layer_size: int = 16,
        hyperparameter_variation: int = 100, variation_factor: float = 0.7):
        """
        trains the model and saves it to local
        uses grid search validation
        """                
        #add wrong input handling
        print("preparing")
        training_data, validation_data, testing_data = data
        #training_data = training_data[:100]
        #inner_layer_count += MO.round(hyperparameter_variation / 10)
        base_hyperparameters = Hyperparameters.from_input(batch_size, gradient_factor, bias_spread, inner_layer_count, inner_layer_size)
        model = Model()
        model = model.__from_input(seed, batch_size, gradient_factor, bias_spread, hyperparameter_variation, variation_factor)
        best_success = 0
        best_model = None
        best_hyperparameters = None
        best_variation = None
        print("running")
        for i in range(len(base_hyperparameters.keys) - 1, -1, -1):
            for j in range(len(base_hyperparameters.keys) - i):  
                hyperparameters = base_hyperparameters.extract_combination(i, j)
                model.__set(input_dimension, output_dimension, inner_layer_count, inner_layer_size, hyperparameters)
                #print("--------------------------------------")
                #print(testing_data[0][1])#
                #print(model.infer(testing_data[0][0]))#
                for k in range(hyperparameter_variation):
                    model.__train(training_data)
                    model.__save()#
                    print(model.__infer_dataset(testing_data))
                    #validation_success = model.__infer_dataset(validation_data)#
                    #print("--------------------------------------")
                    #print(testing_data[0][1])#
                    #print(model.infer(testing_data[0][0]))#
                    #if validation_success > best_success:                    
                    #    best_success = validation_success
                    #    best_model = deepcopy(model)
                    #    best_hyperparameters = deepcopy(hyperparameters)
                    #    best_variation = k
                    #    print("YAY")
                    #    print(f"New best validation success:{best_success}")                    
                    #    print(f"Hyperparameters:{hyperparameters.keys}")
                    #    print(f"Hyperparameter variation:{k}")
                    #    print("--------------------------------------------------------")
                    #else:
                    #    print("NAY")
                    #    print(f"Previous best validation success:{best_success}")                    
                    #    print(f"Hyperparameters:{hyperparameters.keys}")
                    #    print(f"Hyperparameter variation:{k}")
                    #    print("--------------------------------------------------------")
                    #model.__shift_parameters(hyperparameters)#
        test_success = best_model.__infer_dataset(testing_data)
        print(f"Testing success:{test_success}")
        print(f"Hyperparameters:{best_hyperparameters.keys}")
        print(f"Hyperparameter variation::{best_variation}")
        print("--------------------------------------------------------")
        save_result = best_model.__save()
        if save_result["status"] == False:
            print(save_result["exception"])
            print("Model was not saved succesfully")
        return (best_model, best_hyperparameters, best_variation)
    
    def infer(self, activations: List[float], layer_index: int = 0) -> List[float]:
        """
        Function for inference
        activations is th input layer
        Always call without setting layer_index, this is a recursive function
        """
        if layer_index < len(self.parameters.weights) - 1:
            layer_activations = [
                MO.sigmoid(x) for x in MO.vector_addition(MO.vector_matrix_product(activations, self.parameters.weights[layer_index]), self.parameters.biases[layer_index])
            ] 
        else:
            return MO.softmax(MO.vector_addition(MO.vector_matrix_product(activations, self.parameters.weights[layer_index]), self.parameters.biases[layer_index]))
        layer_index += 1
        return self.infer(layer_activations, layer_index)

    #infrastructure

    def __train(self, training_data: List[Tuple[List[float], int]]):
        training_data = DataManager.make_batches(training_data, self.batch_size)  
        counter = 1
        gradient_factor = 1
        shifted = False
        last_loss_avg = None
        for batch in training_data:  
            loss_avg = 0.0      
            print(f"Training on batch {self.batch_size * (counter - 1)} - {self.batch_size * counter}")      
            step = Parameters.from_dimensions(self.dimensions, True)
            for i in range(len(batch)):
                activations = self.__forward([batch[i][0]])
                loss = MO.cross_entropy(activations[-1], batch[i][1])
                loss_avg += loss[batch[i][1]]                  
                loss[batch[i][1]] = loss[batch[i][1]] - 1
                step = self.__back_propagation(activations, loss, step)
            sum = 0.0
            for element in step.weights[2][1]:
                sum += element
            print(f"size of weights layer 2 row 1: {math.sqrt(sum)}")
            print(f"loss_avg: {loss_avg / self.batch_size}")
            print(f"gradient_factor: {gradient_factor}")
            for i in range(len((self.dimensions)) - 1): 
                for j in range(len((self.parameters.biases[i]))):
                    change = (self.parameters.biases[i][j] - step.biases[i][j]) / self.batch_size
                    self.parameters.biases[i][j] += self.parameters.biases[i][j] * change
                for j in range(len(self.parameters.weights[i])):
                    for k in range(len(self.parameters.weights[i][j])):
                        change = (self.parameters.weights[i][j][k] - self.parameters.weights[i][j][k]) / self.batch_size
                        self.parameters.weights[i][j][k] += self.parameters.weights[i][j][k] * change
            if last_loss_avg != None:
                if (loss_avg / self.batch_size) >= last_loss_avg:
                    if not shifted:
                        gradient_factor = self.gradient_factor
                        shifted = True
                    else:
                        gradient_factor *= gradient_factor             
            last_loss_avg = loss_avg / self.batch_size              
            counter += 1

    def __forward(self, activations: List[List[float]], layer_index: int = 0) -> List[List[float]]:
        """
        Forward pass
        Function for training
        activations (Input) must look like this:
        activations[0] is the input layer
        Always call without setting layer_index, this is a recursive function
        """    
        if layer_index < len(self.parameters.weights) - 1:
            activations.append([MO.sigmoid(x) for x in MO.vector_addition(MO.vector_matrix_product(activations[layer_index], self.parameters.weights[layer_index]), self.parameters.biases[layer_index])])
        else:
            activations.append(MO.softmax(MO.vector_addition(MO.vector_matrix_product(activations[layer_index], self.parameters.weights[layer_index]), self.parameters.biases[layer_index])))
            return activations
        layer_index += 1
        return self.__forward(activations, layer_index)
        
    def __back_propagation(self, activations: List[List[float]], delta: List[float], step: Parameters, layer_index: int = 1) -> Parameters:
        """
        Back propagation
        Function for training
        activations must be from __forward
        Always call without setting layer_index, this is arecursive function
        Always call without setting loss, this is a recursive function
        """
        #delta is desired change for single layers (partial derivation of Z() to loss)

        #updating biases and weights with delta        
        #problem
        step.biases[-layer_index] = MO.vector_addition(step.biases[-layer_index], delta)
        #step.weights[-layer_index] = MO.update_matrix(step.weights[-layer_index], delta, activations[-(layer_index + 1)])
        for i in range(len(delta)):
            for j in range(len(activations[-(layer_index + 1)])):
                step.weights[-layer_index][i][j] += delta[i] * activations[-(layer_index + 1)][j]

        #step.biases[-layer_index] = MO.vector_addition(self.parameters.biases[-layer_index], delta)
        #step.weights[-layer_index] = MO.update_matrix(
        #    activations[-(layer_index + 1)], 
        #    MO.update_matrix(
        #        delta, 
        #        self.parameters.weights[-layer_index],
        #        self.parameters.transposed_map[-layer_index]
        #    )
        #)
        if len(activations) - (layer_index + 1) == 0:
            return step
        #partial derivation of Z to loss:
        #product of weights and delta from last layer
        #problem
        delta = MO.vector_matrix_product(
            delta, 
            self.parameters.weights[-layer_index],
            self.parameters.transposed_map[-layer_index]
        )
        #partial derivation of Z to loss - continuing:
        #product of components - hadamard product
        #product of derivation of sigmoid with every component of delta
        #problem
        delta = [
            delta[i] * 
            (activations[-(layer_index + 1)][i] * (1 - activations[-(layer_index + 1)][i])) #derivation of sigmoid
            for i in range(len(activations[-(layer_index + 1)]))
        ]
        
        layer_index += 1
        return self.__back_propagation(activations, delta, step, layer_index)
    
    def __shift_parameters(self, hyperparameters: List[str]) -> dict:
        holder = deepcopy(hyperparameters)
        for i in range(len(holder)):
            if hyperparameters[i] == "batch_size":
                self.batch_size += 10
            elif hyperparameters[i] == "gradient_factor":
                self.gradient_factor *= self.variation_factor
            #elif hyperparameters[i] == "shift_factor":
            #    self.shift_factor *= self.variation_factor
            elif hyperparameters[i] == "bias_spread":
                self.bias_spread += 10
            else:
                self.dimensions[int(hyperparameters[i])] += 1
            holder.pop(i)   
            if i == len(holder):
                break     
        self.parameters = Parameters.from_dimensions(self.dimensions, False, self.bias_spread, self.seed)

    def infer_dataset(self, data: List[Tuple[List[float], int]]) -> float:
        success = 0
        #wu = 0
        for datum in data:
            classification = self.infer(datum[0])
            if classification.index(MO.max(classification)) == datum[1]:
                success += 1
            #wu += 1
            #if wu % 1000 == 0:
            #    print(wu)
        return success / len(data)

    def __save(self) -> dict:
        exception = None
        model_dict = self.__dict__        
        model_dict["biases"] = self.parameters.biases
        model_dict["weights"] = self.parameters.weights
        model_dict.__delitem__("parameters")
        try:
            if os.path.exists(self.path) == False:
                os.makedirs(os.path.dirname(self.path), exist_ok=True)
            with open(self.path, "w") as f:
                f.write(orjson.dumps(
                    model_dict, 
                    option=orjson.OPT_INDENT_2).decode()
                )
        except Exception as e:
            exception = e
        return {
            "status": True if exception is None else False,
            "exception": exception
        }
        
    def load(self, path: str) -> dict:
        exception = None
        try:
            model_dict = dict(orjson.loads(open(path).read()))
            model_dict["parameters"] = Parameters(model_dict["biases"], model_dict["weights"])
            model_dict.__delitem__("biases")
            model_dict.__delitem__("weights")
            self.__dict__ = model_dict
        except Exception as e:
            exception = e
            self = Model()
        return {
            "status": True if exception is None else False,
            "exception": exception
        }   