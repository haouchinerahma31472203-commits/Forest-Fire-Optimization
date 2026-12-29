
import gurobipy as gp
from gurobipy import GRB


# ==================================================
# 1. DATA
# ==================================================

areas = ["J", "A", "Z", "T", "C", "M", "X", "E"]

names = {
    "J": "Jijel",
    "A": "El Aouana",
    "Z": "Ziama Mansouriah",
    "T": "Taher",
    "C": "Chekfa",
    "M": "El Milia",
    "X": "Texenna",
    "E": "Erraguene"
}

risk = {
    "J": 2,
    "A": 3,
    "Z": 4,
    "T": 2,
    "C": 3,
    "M": 4,
    "X": 5,
    "E": 5
}

population = {
    "J": 134839,
    "A": 13273,
    "Z": 12642,
    "T": 77367,
    "C": 26553,
    "M": 78087,
    "X": 15682,
    "E": 2532
}

travel_time = {
    "J": [5, 18, 35, 25, 32, 55, 48, 62],
    "A": [18, 5, 20, 34, 42, 65, 52, 70],
    "Z": [35, 20, 5, 48, 55, 78, 38, 66],
    "T": [25, 34, 48, 5, 18, 32, 42, 45],
    "C": [32, 42, 55, 18, 5, 25, 40, 48],
    "M": [55, 65, 78, 32, 25, 5, 60, 38],
    "X": [48, 52, 38, 42, 40, 60, 5, 28],
    "E": [62, 70, 66, 45, 48, 38, 28, 5]
}

d = {}

for i in areas:
    for j in areas:
        d[i, j] = travel_time[i][areas.index(j)]

population_weights = {}

for i in areas:
    population_weights[i] = population[i] / 1000


# ==================================================
# 2. FACILITY LOCATION MODEL
# ==================================================

def facility_location(P=4, weights=None,
                      title="FACILITY LOCATION"):

    if weights is None:
        weights = risk

    model = gp.Model(title)
    model.Params.OutputFlag = 0

    # Decision variables
    x = model.addVars(
        areas, areas,
        vtype=GRB.BINARY,
        name="x"
    )

    y = model.addVars(
        areas,
        vtype=GRB.BINARY,
        name="y"
    )

    # Objective function
    model.setObjective(
        gp.quicksum(
            weights[i] * d[i, j] * x[i, j]
            for i in areas
            for j in areas
        ),
        GRB.MINIMIZE
    )

    # Each area is assigned to exactly one base
    for i in areas:
        model.addConstr(
            gp.quicksum(x[i, j] for j in areas) == 1
        )

    # Assignment only to selected bases
    for i in areas:
        for j in areas:
            model.addConstr(x[i, j] <= y[j])

    # Select exactly P bases
    model.addConstr(
        gp.quicksum(y[j] for j in areas) == P
    )

    model.optimize()

    if model.Status == GRB.OPTIMAL:

        print("\n================================")
        print(title)
        print("================================")

        print("Objective value:", round(model.ObjVal, 2))

        print("\nSelected bases:")

        for j in areas:
            if y[j].X > 0.5:
                print(names[j])

        print("\nAssignments:")

        for i in areas:
            for j in areas:
                if x[i, j].X > 0.5:
                    print(
                        names[i], "->", names[j],
                        "| Time:", d[i, j], "minutes"
                    )

        return model.ObjVal

    else:
        print("No optimal solution found.")
        return None


# ==================================================
# 3. SHORTEST PATH MODEL
# ==================================================

edges = [
    ("J", "A", 18),
    ("A", "Z", 20),
    ("J", "T", 25),
    ("T", "C", 18),
    ("C", "M", 25),
    ("T", "M", 32),
    ("M", "E", 38),
    ("T", "E", 45),
    ("Z", "X", 38),
    ("X", "E", 28),
    ("T", "X", 42),
    ("C", "X", 40)
]


def shortest_path():

    model = gp.Model("SHORTEST_PATH")
    model.Params.OutputFlag = 0

    # Create both directions for every road
    arcs = []

    cost = {}

    for i, j, t in edges:
        arcs.append((i, j))
        arcs.append((j, i))

        cost[i, j] = t
        cost[j, i] = t

    # Decision variables
    z = model.addVars(
        arcs,
        vtype=GRB.BINARY,
        name="z"
    )

    # Objective: minimize total travel time
    model.setObjective(
        gp.quicksum(
            cost[i, j] * z[i, j]
            for i, j in arcs
        ),
        GRB.MINIMIZE
    )

    # Flow conservation constraints
    for v in areas:

        outgoing = gp.quicksum(
            z[i, j]
            for i, j in arcs
            if i == v
        )

        incoming = gp.quicksum(
            z[i, j]
            for i, j in arcs
            if j == v
        )

        if v == "T":
            model.addConstr(outgoing - incoming == 1)

        elif v == "E":
            model.addConstr(outgoing - incoming == -1)

        else:
            model.addConstr(outgoing - incoming == 0)

    model.optimize()

    if model.Status == GRB.OPTIMAL:

        print("\n================================")
        print("SHORTEST PATH RESULTS")
        print("================================")

        print("Starting point: Taher")
        print("Destination: Erraguene")

        print("Selected roads:")

        for i, j in arcs:
            if z[i, j].X > 0.5:
                print(names[i], "->", names[j])

        print("Minimum travel time:",
              round(model.ObjVal, 2), "minutes")

    else:
        print("No optimal path found.")


# ==================================================
# 4. RESOURCE ALLOCATION MODEL
# ==================================================

engine_demand = {
    "J": 12,
    "A": 8,
    "Z": 10,
    "T": 9,
    "C": 8,
    "M": 12,
    "X": 10,
    "E": 11
}

personnel_demand = {
    "J": 100,
    "A": 70,
    "Z": 80,
    "T": 90,
    "C": 70,
    "M": 100,
    "X": 90,
    "E": 90
}


def resource_allocation(engine_budget=56,
                         personnel_budget=520):

    model = gp.Model("RESOURCE_ALLOCATION")
    model.Params.OutputFlag = 0

    # Decision variables
    engines = model.addVars(
        areas,
        vtype=GRB.INTEGER,
        lb=0,
        name="engines"
    )

    personnel = model.addVars(
        areas,
        vtype=GRB.INTEGER,
        lb=0,
        name="personnel"
    )

    # Objective function
    model.setObjective(
        gp.quicksum(
            risk[i] * (
                0.5 * engines[i] / engine_demand[i]
                + 0.5 * personnel[i] / personnel_demand[i]
            )
            for i in areas
        ),
        GRB.MAXIMIZE
    )

    # Available resources
    model.addConstr(
        gp.quicksum(engines[i] for i in areas)
        <= engine_budget
    )

    model.addConstr(
        gp.quicksum(personnel[i] for i in areas)
        <= personnel_budget
    )

    # Demand constraints
    for i in areas:
        model.addConstr(
            engines[i] <= engine_demand[i]
        )

        model.addConstr(
            personnel[i] <= personnel_demand[i]
        )

    model.optimize()

    if model.Status == GRB.OPTIMAL:

        print("\n================================")
        print("RESOURCE ALLOCATION RESULTS")
        print("================================")

        print("Available engines:", engine_budget)
        print("Available personnel:", personnel_budget)

        print("\nAllocation by municipality:")

        for i in areas:
            print(
                names[i],
                "| Engines:", int(round(engines[i].X)),
                "| Personnel:", int(round(personnel[i].X))
            )

        print("Objective value:", round(model.ObjVal, 4))

    else:
        print("No optimal allocation found.")


# ==================================================
# 5. POPULATION-BASED MODEL
# ==================================================

def population_analysis():

    print("\nPOPULATION-BASED ANALYSIS")

    facility_location(
        P=4,
        weights=population_weights,
        title="POPULATION-BASED FACILITY LOCATION"
    )


# ==================================================
# 6. SCENARIO ANALYSIS
# ==================================================

def scenario_analysis():

    print("\n================================")
    print("SCENARIO ANALYSIS")
    print("================================")

    print("\nSCENARIO S0: FOUR BASES")
    facility_location(P=4)

    print("\nSCENARIO S1: THREE BASES")
    facility_location(P=3)

    print("\nSCENARIO S2: FIVE BASES")
    facility_location(P=5)

    print("\nSCENARIO S3: REDUCED ENGINE BUDGET")

    resource_allocation(
        engine_budget=45,
        personnel_budget=520
    )


# ==================================================
# 7. MAIN PROGRAM
# ==================================================

def main():

    print("======================================")
    print("FOREST-FIRE RESPONSE OPTIMIZATION")
    print("WILAYA OF JIJEL")
    print("======================================")

    # Model 1
    facility_location(
        P=4,
        title="FACILITY LOCATION MODEL"
    )

    # Model 2
    shortest_path()

    # Model 3
    resource_allocation(
        engine_budget=56,
        personnel_budget=520
    )

    # Population model
    population_analysis()

    # Scenario analysis
    scenario_analysis()

    print("\n======================================")
    print("END OF PROGRAM")
    print("======================================")


if __name__ == "__main__":
    main()


