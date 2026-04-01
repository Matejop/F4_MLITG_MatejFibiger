from data_manager import DataManager
from objects.model import Model

if __name__ == "__main__":
    data = DataManager.load_data()
    training, validation, testing = data
    model = Model()
    model.load("C:\\Users\\matej\\source\\MLITG\\src\\objects\\../../models\\cb9b1a5c78f5b15db498ef0fcc493003.json")
    print(model.infer_dataset(testing))
    #model, testing_result = Model.fit(data, 784, 10)
    #model = Model.__load()
    #model.__infer_dataset()