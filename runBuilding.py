import pandas as pd 
from singleBuilding import singlemodelBuilder
from stackBuilding import stackModelBuilder

df = pd.read_excel('dataset/dataset.xlsx')
X = df.drop(columns = ['HV'])
y = df['HV']

random_states = [0,42,69,19989786]
for state in random_states:
    basetypes = ['svr', 'knn', 'ann', 'xgb']
    for btype in basetypes:
        print(f"Start Training Model: {btype}")
        mb = singlemodelBuilder(X, y, btype, random_state=state)
        mb.hypertuning()
        stats = mb.get_cv_stats()
        prediction = mb.get_cv_prediction()
        mb.save_stats(stats)
        mb.save_prediction(prediction)
        print(f"Finish Training Model: {btype}")

    metatypes = ['svr', 'xgb', 'ann', 'knn']
    for mtype in metatypes:
        print(f"Start Training Meta-Model: {mtype}")
        for btype in basetypes:
            print(f"Start Training Model: {btype}")
            sb = stackModelBuilder(X.copy(), y, base_type=btype , meta_type=mtype, random_state=state)
            sb.hypertuning(verbose=1)
            stats = sb.get_cv_stats()
            prediction = sb.get_cv_prediction()
            sb.save_stats(stats)
            sb.save_prediction(prediction)
            print(f"Finish Training Model: {btype}")
        print(f"Finish Training Meta-Model: {mtype}")