
# Delivery Network Simulator

This repository contains a Python delivery network simulator called
`delivery_simulator.py`.

## Problem solved

The program simulates a logistics network with:

- A map represented as a directed graph.
- Vehicles that can carry packages and move along routes.
- Packages with origins, destinations, weights, and priorities.
- A traffic model that modifies edge costs over time.
- Route planning using Dijkstra and A* search algorithms.
- Scenario building, saving, and loading.

The simulator helps demonstrate how delivery route planning works in a
simplified city environment.

## How to run

1. Open a terminal in this project folder.
2. Run the simulator with:

   ```bash
   python delivery_simulator.py
   ```

3. Follow the menu options to load a default or random scenario, advance the
   simulation, and assign packages to vehicles.

## Features

- `ScenarioBuilder` creates sample and random delivery scenarios.
- `LogisticsNetwork` manages vehicles, packages, hubs, and traffic.
- `RoutePlanner` calculates efficient delivery routes.
- `TrafficModel` simulates dynamic route congestion.
- CLI interface for step-by-step simulation control.

## File contents

- `delivery_simulator.py`: The main program with classes, route planning,
  simulation logic, and interactive CLI.
- `README.md`: This explanation of the problem, the solution, and how to run it.

## Extending the simulator

Possible extensions include:

- Adding package pickup and dropoff windows.
- Introducing delivery deadlines and penalties.
- Visualizing the network and routes.
- Supporting different vehicle types and costs.
- Adding more realistic traffic and weather models.
