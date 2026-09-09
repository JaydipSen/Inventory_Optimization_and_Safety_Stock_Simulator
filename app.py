# ================================================================
# INVENTORY OPTIMIZATION & SAFETY STOCK SIMULATOR
# ================================================================
#
# A Monte Carlo based Streamlit application for teaching:
#
#   - Demand variability
#   - Lead-time variability
#   - Safety stock
#   - Reorder point
#   - Service level
#   - Stockout risk
#   - Inventory cost
#   - Shortage cost
#   - EOQ
#   - Inventory policy comparison
#   - Sensitivity analysis
#
# ================================================================

import streamlit as st
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
from statistics import NormalDist


# ================================================================
# PAGE CONFIGURATION
# ================================================================

st.set_page_config(
    page_title="Inventory Optimization & Safety Stock Simulator",
    page_icon="📦",
    layout="wide"
)


# ================================================================
# CUSTOM CSS
# ================================================================

st.markdown(
    """
    <style>

    .main-title {
        font-size: 38px;
        font-weight: 700;
        margin-bottom: 5px;
    }

    .subtitle {
        font-size: 18px;
        color: #666666;
        margin-bottom: 25px;
    }

    .metric-card {
        padding: 10px;
        border-radius: 10px;
        text-align: center;
    }

    .section-title {
        font-size: 25px;
        font-weight: 650;
        margin-top: 20px;
        margin-bottom: 10px;
    }

    .small-text {
        font-size: 14px;
        color: #666666;
    }

    </style>
    """,
    unsafe_allow_html=True
)


# ================================================================
# TITLE
# ================================================================

st.markdown(
    '<div class="main-title">📦 Inventory Optimization & Safety Stock Simulator</div>',
    unsafe_allow_html=True
)

st.markdown(
    """
    <div class="subtitle">
    Explore how demand variability, lead-time uncertainty and service-level
    targets affect safety stock, reorder points, stockout risk and inventory cost.
    </div>
    """,
    unsafe_allow_html=True
)


# ================================================================
# HELPER FUNCTIONS
# ================================================================

def z_value(service_level):
    """
    Convert service level into standard normal z-value.
    """

    return NormalDist().inv_cdf(service_level)


def calculate_safety_stock(
    avg_daily_demand,
    daily_demand_std,
    avg_lead_time,
    lead_time_std,
    service_level
):
    """
    Safety stock calculation considering both
    demand and lead-time variability.

    sigma_DLT =
        sqrt(
            L * sigma_D^2 +
            D^2 * sigma_L^2
        )

    SS = z * sigma_DLT
    """

    z = z_value(service_level)

    sigma_dlt = np.sqrt(
        avg_lead_time * daily_demand_std ** 2
        +
        avg_daily_demand ** 2 * lead_time_std ** 2
    )

    safety_stock = z * sigma_dlt

    return safety_stock, sigma_dlt, z


def calculate_rop(
    avg_daily_demand,
    avg_lead_time,
    safety_stock
):
    """
    Reorder Point = Expected demand during lead time + Safety Stock
    """

    lead_time_demand = avg_daily_demand * avg_lead_time

    rop = lead_time_demand + safety_stock

    return rop, lead_time_demand


def calculate_eoq(
    annual_demand,
    ordering_cost,
    annual_holding_cost
):
    """
    EOQ = sqrt(2DS/H)
    """

    if annual_holding_cost <= 0:
        return 0

    if ordering_cost <= 0:
        return 0

    if annual_demand <= 0:
        return 0

    eoq = np.sqrt(
        (2 * annual_demand * ordering_cost)
        / annual_holding_cost
    )

    return eoq


# ================================================================
# MONTE CARLO SIMULATION
# ================================================================

def run_inventory_simulation(
    avg_daily_demand,
    daily_demand_std,
    avg_lead_time,
    lead_time_std,
    safety_stock,
    rop,
    order_quantity,
    holding_cost_unit_week,
    shortage_cost_unit,
    simulation_days,
    simulations,
    seed
):
    """
    Monte Carlo inventory simulation.

    Assumptions:
    - Lost-sales model.
    - Demand is normally distributed and truncated at zero.
    - Lead time is normally distributed and rounded to whole days.
    - Replenishment occurs after the simulated lead time.
    - Orders are triggered using inventory position.
    - Inventory position = on-hand inventory + outstanding orders.
    """

    rng = np.random.default_rng(seed)

    all_results = []

    sample_inventory = None
    sample_demand = None
    sample_receipts = None
    sample_orders = None
    sample_shortage = None
    sample_lead_times = None

    weekly_holding_rate = holding_cost_unit_week / 7

    for sim in range(simulations):

        inventory = float(rop + safety_stock)

        pipeline = {}

        total_shortage = 0
        total_demand = 0
        total_filled = 0
        total_holding_cost = 0
        total_shortage_cost = 0

        stockout_days = 0
        order_count = 0

        inventory_history = []
        demand_history = []
        receipt_history = []
        order_history = []
        shortage_history = []
        lead_time_history = []

        for day in range(1, simulation_days + 1):

            # ----------------------------------------------------
            # RECEIVE ORDERS DUE TODAY
            # ----------------------------------------------------

            receipt = pipeline.pop(day, 0)

            inventory += receipt

            # ----------------------------------------------------
            # GENERATE DAILY DEMAND
            # ----------------------------------------------------

            if daily_demand_std > 0:

                demand = rng.normal(
                    avg_daily_demand,
                    daily_demand_std
                )

                demand = max(0, demand)

            else:

                demand = avg_daily_demand

            demand = int(round(demand))

            # ----------------------------------------------------
            # SATISFY DEMAND
            # ----------------------------------------------------

            if inventory >= demand:

                fulfilled = demand
                shortage = 0

                inventory -= demand

            else:

                fulfilled = max(0, inventory)

                shortage = demand - fulfilled

                inventory = 0

                stockout_days += 1

            # ----------------------------------------------------
            # COSTS
            # ----------------------------------------------------

            holding_cost = inventory * weekly_holding_rate

            shortage_cost = shortage * shortage_cost_unit

            total_holding_cost += holding_cost
            total_shortage_cost += shortage_cost

            # ----------------------------------------------------
            # INVENTORY POSITION
            # ----------------------------------------------------

            pipeline_units = sum(pipeline.values())

            inventory_position = inventory + pipeline_units

            # ----------------------------------------------------
            # REORDER DECISION
            # ----------------------------------------------------

            order_qty = 0
            generated_lead_time = np.nan

            if inventory_position <= rop:

                order_qty = order_quantity

                # Generate positive lead time
                if lead_time_std > 0:

                    generated_lead_time = int(
                        round(
                            rng.normal(
                                avg_lead_time,
                                lead_time_std
                            )
                        )
                    )

                    generated_lead_time = max(
                        1,
                        generated_lead_time
                    )

                else:

                    generated_lead_time = max(
                        1,
                        int(round(avg_lead_time))
                    )

                arrival_day = day + generated_lead_time

                if arrival_day <= simulation_days + 100:

                    pipeline[arrival_day] = (
                        pipeline.get(arrival_day, 0)
                        + order_qty
                    )

                order_count += 1

            # ----------------------------------------------------
            # STORE RESULTS
            # ----------------------------------------------------

            total_demand += demand
            total_filled += fulfilled
            total_shortage += shortage

            inventory_history.append(inventory)
            demand_history.append(demand)
            receipt_history.append(receipt)
            order_history.append(order_qty)
            shortage_history.append(shortage)
            lead_time_history.append(generated_lead_time)

        # --------------------------------------------------------
        # SIMULATION-LEVEL METRICS
        # --------------------------------------------------------

        service_level = (
            total_filled / total_demand
            if total_demand > 0
            else 1
        )

        average_inventory = np.mean(inventory_history)

        minimum_inventory = np.min(inventory_history)

        maximum_inventory = np.max(inventory_history)

        total_cost = (
            total_holding_cost
            +
            total_shortage_cost
        )

        all_results.append(
            {
                "Simulation": sim + 1,
                "Average Inventory": average_inventory,
                "Minimum Inventory": minimum_inventory,
                "Maximum Inventory": maximum_inventory,
                "Total Demand": total_demand,
                "Total Filled": total_filled,
                "Total Shortage": total_shortage,
                "Service Level": service_level * 100,
                "Stockout Days": stockout_days,
                "Stockout Probability": (
                    stockout_days / simulation_days
                ) * 100,
                "Holding Cost": total_holding_cost,
                "Shortage Cost": total_shortage_cost,
                "Total Cost": total_cost,
                "Number of Orders": order_count
            }
        )

        # --------------------------------------------------------
        # SAVE FIRST SIMULATION FOR DETAILED VISUALIZATION
        # --------------------------------------------------------

        if sim == 0:

            sample_inventory = inventory_history
            sample_demand = demand_history
            sample_receipts = receipt_history
            sample_orders = order_history
            sample_shortage = shortage_history
            sample_lead_times = lead_time_history

    results_df = pd.DataFrame(all_results)

    return (
        results_df,
        sample_inventory,
        sample_demand,
        sample_receipts,
        sample_orders,
        sample_shortage,
        sample_lead_times
    )


# ================================================================
# SENSITIVITY ANALYSIS FUNCTION
# ================================================================

def evaluate_safety_stock_levels(
    avg_daily_demand,
    daily_demand_std,
    avg_lead_time,
    lead_time_std,
    base_rop,
    order_quantity,
    holding_cost,
    shortage_cost,
    simulation_days,
    simulations,
    safety_stock_values,
    seed
):

    records = []

    for ss in safety_stock_values:

        rop = (
            avg_daily_demand * avg_lead_time
            + ss
        )

        (
            result_df,
            _,
            _,
            _,
            _,
            _,
            _
        ) = run_inventory_simulation(
            avg_daily_demand=avg_daily_demand,
            daily_demand_std=daily_demand_std,
            avg_lead_time=avg_lead_time,
            lead_time_std=lead_time_std,
            safety_stock=ss,
            rop=rop,
            order_quantity=order_quantity,
            holding_cost_unit_week=holding_cost,
            shortage_cost_unit=shortage_cost,
            simulation_days=simulation_days,
            simulations=simulations,
            seed=seed
        )

        records.append(
            {
                "Safety Stock": ss,
                "Reorder Point": rop,
                "Average Inventory":
                    result_df["Average Inventory"].mean(),
                "Stockout Probability":
                    result_df["Stockout Probability"].mean(),
                "Service Level":
                    result_df["Service Level"].mean(),
                "Expected Shortage":
                    result_df["Total Shortage"].mean(),
                "Holding Cost":
                    result_df["Holding Cost"].mean(),
                "Shortage Cost":
                    result_df["Shortage Cost"].mean(),
                "Total Cost":
                    result_df["Total Cost"].mean()
            }
        )

    return pd.DataFrame(records)


# ================================================================
# SIDEBAR
# ================================================================

st.sidebar.header("⚙️ Model Inputs")

st.sidebar.subheader("Demand")

avg_daily_demand = st.sidebar.number_input(
    "Average daily demand",
    min_value=1.0,
    value=100.0,
    step=5.0
)

daily_demand_std = st.sidebar.number_input(
    "Daily demand standard deviation",
    min_value=0.0,
    value=20.0,
    step=5.0
)

st.sidebar.subheader("Lead Time")

avg_lead_time = st.sidebar.number_input(
    "Average lead time (days)",
    min_value=1.0,
    value=5.0,
    step=1.0
)

lead_time_std = st.sidebar.number_input(
    "Lead-time standard deviation (days)",
    min_value=0.0,
    value=1.0,
    step=0.5
)

st.sidebar.subheader("Service Level")

service_level_percent = st.sidebar.select_slider(
    "Target service level",
    options=[
        90,
        92,
        95,
        97,
        98,
        99,
        99.5
    ],
    value=95
)

service_level = service_level_percent / 100

st.sidebar.subheader("Cost Parameters")

ordering_cost = st.sidebar.number_input(
    "Ordering cost per order ($)",
    min_value=0.0,
    value=50.0,
    step=5.0
)

holding_cost = st.sidebar.number_input(
    "Holding cost per unit per week ($)",
    min_value=0.0,
    value=2.0,
    step=0.25
)

shortage_cost = st.sidebar.number_input(
    "Shortage cost per unit ($)",
    min_value=0.0,
    value=15.0,
    step=1.0
)

st.sidebar.subheader("Order Quantity")

order_quantity_method = st.sidebar.radio(
    "Order quantity method",
    [
        "EOQ",
        "User-defined"
    ]
)

annual_demand = avg_daily_demand * 365

annual_holding_cost = holding_cost * 52

eoq = calculate_eoq(
    annual_demand,
    ordering_cost,
    annual_holding_cost
)

if order_quantity_method == "EOQ":

    order_quantity = max(
        1,
        int(round(eoq))
    )

    st.sidebar.info(
        f"Calculated EOQ: {order_quantity:,.0f} units"
    )

else:

    order_quantity = st.sidebar.number_input(
        "Order quantity",
        min_value=1,
        value=500,
        step=10
    )

st.sidebar.subheader("Simulation")

simulation_days = st.sidebar.number_input(
    "Simulation horizon (days)",
    min_value=30,
    max_value=3650,
    value=365,
    step=30
)

simulations = st.sidebar.number_input(
    "Number of Monte Carlo simulations",
    min_value=100,
    max_value=20000,
    value=2000,
    step=100
)

seed = st.sidebar.number_input(
    "Random seed",
    min_value=0,
    value=42,
    step=1
)

st.sidebar.markdown("---")

run_button = st.sidebar.button(
    "🚀 Run Simulation",
    type="primary",
    use_container_width=True
)


# ================================================================
# BASE CALCULATIONS
# ================================================================

safety_stock, sigma_dlt, z = calculate_safety_stock(
    avg_daily_demand,
    daily_demand_std,
    avg_lead_time,
    lead_time_std,
    service_level
)

rop, lead_time_demand = calculate_rop(
    avg_daily_demand,
    avg_lead_time,
    safety_stock
)


# ================================================================
# RUN SIMULATION
# ================================================================

if run_button or "simulation_results" not in st.session_state:

    (
        results_df,
        sample_inventory,
        sample_demand,
        sample_receipts,
        sample_orders,
        sample_shortage,
        sample_lead_times
    ) = run_inventory_simulation(
        avg_daily_demand=avg_daily_demand,
        daily_demand_std=daily_demand_std,
        avg_lead_time=avg_lead_time,
        lead_time_std=lead_time_std,
        safety_stock=safety_stock,
        rop=rop,
        order_quantity=order_quantity,
        holding_cost_unit_week=holding_cost,
        shortage_cost_unit=shortage_cost,
        simulation_days=simulation_days,
        simulations=simulations,
        seed=seed
    )

    st.session_state["simulation_results"] = results_df
    st.session_state["sample_inventory"] = sample_inventory
    st.session_state["sample_demand"] = sample_demand
    st.session_state["sample_receipts"] = sample_receipts
    st.session_state["sample_orders"] = sample_orders
    st.session_state["sample_shortage"] = sample_shortage
    st.session_state["sample_lead_times"] = sample_lead_times


# ================================================================
# RETRIEVE RESULTS
# ================================================================

results_df = st.session_state["simulation_results"]

sample_inventory = st.session_state["sample_inventory"]
sample_demand = st.session_state["sample_demand"]
sample_receipts = st.session_state["sample_receipts"]
sample_orders = st.session_state["sample_orders"]
sample_shortage = st.session_state["sample_shortage"]
sample_lead_times = st.session_state["sample_lead_times"]


# ================================================================
# CALCULATE SUMMARY METRICS
# ================================================================

expected_average_inventory = (
    results_df["Average Inventory"].mean()
)

expected_min_inventory = (
    results_df["Minimum Inventory"].mean()
)

expected_shortage = (
    results_df["Total Shortage"].mean()
)

expected_stockout_probability = (
    results_df["Stockout Probability"].mean()
)

expected_service_level = (
    results_df["Service Level"].mean()
)

expected_holding_cost = (
    results_df["Holding Cost"].mean()
)

expected_shortage_cost = (
    results_df["Shortage Cost"].mean()
)

expected_total_cost = (
    results_df["Total Cost"].mean()
)

average_orders = (
    results_df["Number of Orders"].mean()
)


# ================================================================
# DASHBOARD
# ================================================================

st.markdown(
    '<div class="section-title">📊 Executive Dashboard</div>',
    unsafe_allow_html=True
)

col1, col2, col3, col4 = st.columns(4)

col1.metric(
    "Safety Stock",
    f"{safety_stock:,.0f} units"
)

col2.metric(
    "Reorder Point",
    f"{rop:,.0f} units"
)

col3.metric(
    "EOQ",
    f"{eoq:,.0f} units"
)

col4.metric(
    "Target Service",
    f"{service_level_percent:.1f}%"
)


col5, col6, col7, col8 = st.columns(4)

col5.metric(
    "Average Inventory",
    f"{expected_average_inventory:,.0f}"
)

col6.metric(
    "Stockout Probability",
    f"{expected_stockout_probability:.2f}%"
)

col7.metric(
    "Expected Shortage",
    f"{expected_shortage:,.0f} units"
)

col8.metric(
    "Expected Total Cost",
    f"${expected_total_cost:,.0f}"
)


# ================================================================
# MODEL SUMMARY
# ================================================================

st.markdown(
    '<div class="section-title">📋 Current Inventory Policy</div>',
    unsafe_allow_html=True
)

summary_table = pd.DataFrame(
    {
        "Parameter": [
            "Average daily demand",
            "Demand standard deviation",
            "Average lead time",
            "Lead-time standard deviation",
            "Target service level",
            "Z-value",
            "Demand during lead time",
            "Std. dev. of lead-time demand",
            "Safety stock",
            "Reorder point",
            "Order quantity",
            "Simulation days",
            "Number of simulations"
        ],
        "Value": [
            f"{avg_daily_demand:,.1f} units",
            f"{daily_demand_std:,.1f} units",
            f"{avg_lead_time:,.1f} days",
            f"{lead_time_std:,.1f} days",
            f"{service_level_percent:.1f}%",
            f"{z:.3f}",
            f"{lead_time_demand:,.1f} units",
            f"{sigma_dlt:,.1f} units",
            f"{safety_stock:,.1f} units",
            f"{rop:,.1f} units",
            f"{order_quantity:,.0f} units",
            f"{simulation_days:,} days",
            f"{simulations:,}"
        ]
    }
)

st.dataframe(
    summary_table,
    use_container_width=True,
    hide_index=True
)


# ================================================================
# MAIN INVENTORY TRAJECTORY
# ================================================================

st.markdown(
    '<div class="section-title">📈 Inventory Trajectory</div>',
    unsafe_allow_html=True
)

days = np.arange(
    1,
    simulation_days + 1
)

fig = go.Figure()

fig.add_trace(
    go.Scatter(
        x=days,
        y=sample_inventory,
        mode="lines",
        name="Inventory",
        line=dict(width=2)
    )
)

fig.add_hline(
    y=rop,
    line_dash="dash",
    annotation_text="Reorder Point"
)

fig.add_hline(
    y=safety_stock,
    line_dash="dot",
    annotation_text="Safety Stock"
)

fig.add_hline(
    y=0,
    line_dash="solid",
    annotation_text="Stockout Level"
)

fig.update_layout(
    title="Example Monte Carlo Inventory Trajectory",
    xaxis_title="Day",
    yaxis_title="Inventory Units",
    hovermode="x unified",
    height=500
)

st.plotly_chart(
    fig,
    use_container_width=True
)


st.info(
    """
    **How to interpret this chart:** Inventory falls as customer demand is
    consumed. When inventory position reaches the reorder point, a new order
    is placed. The replenishment arrives after the simulated lead time.
    Safety stock provides protection against unusually high demand and/or
    delayed replenishment.
    """
)


# ================================================================
# TABS
# ================================================================

tabs = st.tabs(
    [
        "📦 Inventory Simulation",
        "🎲 Demand & Lead Time",
        "⚠️ Risk Analysis",
        "💰 Cost Analysis",
        "📉 Sensitivity Analysis",
        "🎯 Policy Optimization",
        "📊 Policy Comparison",
        "🎓 Learning Notes"
    ]
)


# ================================================================
# TAB 1 — INVENTORY SIMULATION
# ================================================================

with tabs[0]:

    st.header("📦 Inventory Simulation")

    simulation_df = pd.DataFrame(
        {
            "Day": days,
            "Demand": sample_demand,
            "Receipts": sample_receipts,
            "Orders Placed": sample_orders,
            "Shortage": sample_shortage,
            "Ending Inventory": sample_inventory
        }
    )

    st.dataframe(
        simulation_df.head(100),
        use_container_width=True,
        hide_index=True
    )

    st.download_button(
        "⬇️ Download Sample Simulation CSV",
        simulation_df.to_csv(index=False),
        file_name="inventory_simulation.csv",
        mime="text/csv"
    )

    st.subheader("Demand and Inventory")

    fig = go.Figure()

    fig.add_trace(
        go.Scatter(
            x=days,
            y=sample_demand,
            name="Demand",
            mode="lines"
        )
    )

    fig.add_trace(
        go.Scatter(
            x=days,
            y=sample_inventory,
            name="Inventory",
            mode="lines"
        )
    )

    fig.update_layout(
        title="Daily Demand and Ending Inventory",
        xaxis_title="Day",
        yaxis_title="Units",
        hovermode="x unified",
        height=500
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    st.subheader("Replenishment Orders")

    order_days = [
        day
        for day, q in zip(days, sample_orders)
        if q > 0
    ]

    order_values = [
        q
        for q in sample_orders
        if q > 0
    ]

    fig = go.Figure()

    fig.add_trace(
        go.Bar(
            x=order_days,
            y=order_values,
            name="Replenishment"
        )
    )

    fig.update_layout(
        title="Replenishment Orders",
        xaxis_title="Day",
        yaxis_title="Order Quantity",
        height=400
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )


# ================================================================
# TAB 2 — DEMAND AND LEAD TIME
# ================================================================

with tabs[1]:

    st.header("🎲 Demand & Lead-Time Analysis")

    col1, col2 = st.columns(2)

    with col1:

        st.subheader("Daily Demand Distribution")

        fig = px.histogram(
            x=sample_demand,
            nbins=30,
            title="Simulated Daily Demand"
        )

        fig.update_layout(
            xaxis_title="Daily Demand",
            yaxis_title="Frequency",
            height=450
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

    with col2:

        st.subheader("Simulated Lead-Time Distribution")

        valid_lead_times = [
            x
            for x in sample_lead_times
            if not np.isnan(x)
        ]

        if len(valid_lead_times) > 0:

            fig = px.histogram(
                x=valid_lead_times,
                nbins=15,
                title="Lead Times Used for Replenishment"
            )

            fig.update_layout(
                xaxis_title="Lead Time (days)",
                yaxis_title="Frequency",
                height=450
            )

            st.plotly_chart(
                fig,
                use_container_width=True
            )

        else:

            st.info(
                "No replenishment lead-time observations were generated "
                "in the displayed simulation."
            )

    st.subheader("Demand Statistics")

    demand_stats = pd.DataFrame(
        {
            "Metric": [
                "Mean",
                "Standard deviation",
                "Minimum",
                "25th percentile",
                "Median",
                "75th percentile",
                "Maximum"
            ],
            "Value": [
                np.mean(sample_demand),
                np.std(sample_demand),
                np.min(sample_demand),
                np.percentile(sample_demand, 25),
                np.median(sample_demand),
                np.percentile(sample_demand, 75),
                np.max(sample_demand)
            ]
        }
    )

    st.dataframe(
        demand_stats,
        use_container_width=True,
        hide_index=True
    )


# ================================================================
# TAB 3 — RISK ANALYSIS
# ================================================================

with tabs[2]:

    st.header("⚠️ Stockout & Risk Analysis")

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Average Stockout Probability",
        f"{expected_stockout_probability:.2f}%"
    )

    col2.metric(
        "Average Service Level",
        f"{expected_service_level:.2f}%"
    )

    col3.metric(
        "Expected Shortage",
        f"{expected_shortage:.1f} units"
    )

    # ------------------------------------------------------------
    # STOCKOUT PROBABILITY DISTRIBUTION
    # ------------------------------------------------------------

    st.subheader("Distribution of Stockout Probability")

    fig = px.histogram(
        results_df,
        x="Stockout Probability",
        nbins=30,
        title="Stockout Probability Across Monte Carlo Simulations"
    )

    fig.update_layout(
        xaxis_title="Stockout Probability (%)",
        yaxis_title="Number of Simulations",
        height=450
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    # ------------------------------------------------------------
    # SERVICE LEVEL DISTRIBUTION
    # ------------------------------------------------------------

    st.subheader("Distribution of Achieved Service Level")

    fig = px.histogram(
        results_df,
        x="Service Level",
        nbins=30,
        title="Achieved Service Level Across Simulations"
    )

    fig.add_vline(
        x=service_level_percent,
        line_dash="dash",
        annotation_text="Target"
    )

    fig.update_layout(
        xaxis_title="Achieved Service Level (%)",
        yaxis_title="Number of Simulations",
        height=450
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    # ------------------------------------------------------------
    # SHORTAGE DISTRIBUTION
    # ------------------------------------------------------------

    st.subheader("Expected Shortage Distribution")

    fig = px.histogram(
        results_df,
        x="Total Shortage",
        nbins=30,
        title="Total Shortage Across Simulations"
    )

    fig.update_layout(
        xaxis_title="Total Shortage (units)",
        yaxis_title="Number of Simulations",
        height=450
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    # ------------------------------------------------------------
    # INVENTORY DISTRIBUTION
    # ------------------------------------------------------------

    st.subheader("Average Inventory Distribution")

    fig = px.histogram(
        results_df,
        x="Average Inventory",
        nbins=30,
        title="Average Inventory Across Simulations"
    )

    fig.update_layout(
        xaxis_title="Average Inventory (units)",
        yaxis_title="Number of Simulations",
        height=450
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )


# ================================================================
# TAB 4 — COST ANALYSIS
# ================================================================

with tabs[3]:

    st.header("💰 Inventory Cost Analysis")

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Expected Holding Cost",
        f"${expected_holding_cost:,.0f}"
    )

    col2.metric(
        "Expected Shortage Cost",
        f"${expected_shortage_cost:,.0f}"
    )

    col3.metric(
        "Expected Total Cost",
        f"${expected_total_cost:,.0f}"
    )

    # ------------------------------------------------------------
    # COST DISTRIBUTION
    # ------------------------------------------------------------

    st.subheader("Total Cost Distribution")

    fig = px.histogram(
        results_df,
        x="Total Cost",
        nbins=30,
        title="Annualized Simulation Cost Distribution"
    )

    fig.add_vline(
        x=expected_total_cost,
        line_dash="dash",
        annotation_text="Mean"
    )

    fig.update_layout(
        xaxis_title="Total Cost ($)",
        yaxis_title="Number of Simulations",
        height=450
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    # ------------------------------------------------------------
    # HOLDING VS SHORTAGE COST
    # ------------------------------------------------------------

    st.subheader("Holding Cost vs Shortage Cost")

    cost_summary = pd.DataFrame(
        {
            "Cost Type": [
                "Holding Cost",
                "Shortage Cost"
            ],
            "Cost": [
                expected_holding_cost,
                expected_shortage_cost
            ]
        }
    )

    fig = px.bar(
        cost_summary,
        x="Cost Type",
        y="Cost",
        title="Expected Cost Decomposition"
    )

    fig.update_layout(
        yaxis_title="Expected Cost ($)",
        height=450
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    # ------------------------------------------------------------
    # COST VS INVENTORY
    # ------------------------------------------------------------

    st.subheader("Average Inventory vs Total Cost")

    fig = px.scatter(
        results_df,
        x="Average Inventory",
        y="Total Cost",
        title="Average Inventory vs Total Cost",
        trendline="ols"
    )

    fig.update_layout(
        xaxis_title="Average Inventory",
        yaxis_title="Total Cost ($)",
        height=500
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )


# ================================================================
# TAB 5 — SENSITIVITY ANALYSIS
# ================================================================

with tabs[4]:

    st.header("📉 Sensitivity Analysis")

    st.write(
        """
        Sensitivity analysis allows students to change one parameter while
        observing how the inventory system responds.
        """
    )

    sensitivity_choice = st.selectbox(
        "Choose sensitivity analysis",
        [
            "Service Level",
            "Demand Variability",
            "Average Lead Time",
            "Lead-Time Variability"
        ]
    )

    # ------------------------------------------------------------
    # SERVICE LEVEL
    # ------------------------------------------------------------

    if sensitivity_choice == "Service Level":

        service_levels = [
            0.90,
            0.92,
            0.95,
            0.97,
            0.98,
            0.99,
            0.995
        ]

        records = []

        for sl in service_levels:

            ss, sigma, z_value_used = calculate_safety_stock(
                avg_daily_demand,
                daily_demand_std,
                avg_lead_time,
                lead_time_std,
                sl
            )

            rop_sl, _ = calculate_rop(
                avg_daily_demand,
                avg_lead_time,
                ss
            )

            (
                temp_results,
                _,
                _,
                _,
                _,
                _,
                _
            ) = run_inventory_simulation(
                avg_daily_demand,
                daily_demand_std,
                avg_lead_time,
                lead_time_std,
                ss,
                rop_sl,
                order_quantity,
                holding_cost,
                shortage_cost,
                simulation_days,
                min(simulations, 1000),
                seed
            )

            records.append(
                {
                    "Service Level": sl * 100,
                    "Z Value": z_value_used,
                    "Safety Stock": ss,
                    "Reorder Point": rop_sl,
                    "Stockout Probability":
                        temp_results[
                            "Stockout Probability"
                        ].mean(),
                    "Expected Shortage":
                        temp_results[
                            "Total Shortage"
                        ].mean(),
                    "Total Cost":
                        temp_results[
                            "Total Cost"
                        ].mean()
                }
            )

        service_df = pd.DataFrame(records)

        st.dataframe(
            service_df.round(2),
            use_container_width=True,
            hide_index=True
        )

        fig = px.line(
            service_df,
            x="Service Level",
            y="Safety Stock",
            markers=True,
            title="Target Service Level vs Safety Stock"
        )

        fig.update_layout(
            xaxis_title="Target Service Level (%)",
            yaxis_title="Safety Stock (units)",
            height=450
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

        fig = px.line(
            service_df,
            x="Service Level",
            y="Total Cost",
            markers=True,
            title="Target Service Level vs Expected Total Cost"
        )

        fig.update_layout(
            xaxis_title="Target Service Level (%)",
            yaxis_title="Expected Total Cost ($)",
            height=450
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

    # ------------------------------------------------------------
    # DEMAND VARIABILITY
    # ------------------------------------------------------------

    elif sensitivity_choice == "Demand Variability":

        std_values = [
            max(1, daily_demand_std * 0.25),
            max(1, daily_demand_std * 0.50),
            max(1, daily_demand_std * 0.75),
            daily_demand_std,
            daily_demand_std * 1.25,
            daily_demand_std * 1.50,
            daily_demand_std * 2.00
        ]

        records = []

        for std in std_values:

            ss, sigma, z_value_used = calculate_safety_stock(
                avg_daily_demand,
                std,
                avg_lead_time,
                lead_time_std,
                service_level
            )

            rop_temp, _ = calculate_rop(
                avg_daily_demand,
                avg_lead_time,
                ss
            )

            (
                temp_results,
                _,
                _,
                _,
                _,
                _,
                _
            ) = run_inventory_simulation(
                avg_daily_demand,
                std,
                avg_lead_time,
                lead_time_std,
                ss,
                rop_temp,
                order_quantity,
                holding_cost,
                shortage_cost,
                simulation_days,
                min(simulations, 1000),
                seed
            )

            records.append(
                {
                    "Demand SD": std,
                    "Safety Stock": ss,
                    "Reorder Point": rop_temp,
                    "Stockout Probability":
                        temp_results[
                            "Stockout Probability"
                        ].mean(),
                    "Total Cost":
                        temp_results[
                            "Total Cost"
                        ].mean()
                }
            )

        demand_sensitivity_df = pd.DataFrame(records)

        st.dataframe(
            demand_sensitivity_df.round(2),
            use_container_width=True,
            hide_index=True
        )

        fig = px.line(
            demand_sensitivity_df,
            x="Demand SD",
            y="Safety Stock",
            markers=True,
            title="Demand Variability vs Safety Stock"
        )

        fig.update_layout(
            xaxis_title="Demand Standard Deviation",
            yaxis_title="Safety Stock",
            height=450
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

        fig = px.line(
            demand_sensitivity_df,
            x="Demand SD",
            y="Stockout Probability",
            markers=True,
            title="Demand Variability vs Stockout Probability"
        )

        fig.update_layout(
            xaxis_title="Demand Standard Deviation",
            yaxis_title="Stockout Probability (%)",
            height=450
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

    # ------------------------------------------------------------
    # AVERAGE LEAD TIME
    # ------------------------------------------------------------

    elif sensitivity_choice == "Average Lead Time":

        lead_values = [
            2,
            3,
            4,
            5,
            6,
            7,
            10
        ]

        records = []

        for lead in lead_values:

            ss, sigma, z_value_used = calculate_safety_stock(
                avg_daily_demand,
                daily_demand_std,
                lead,
                lead_time_std,
                service_level
            )

            rop_temp, _ = calculate_rop(
                avg_daily_demand,
                lead,
                ss
            )

            (
                temp_results,
                _,
                _,
                _,
                _,
                _,
                _
            ) = run_inventory_simulation(
                avg_daily_demand,
                daily_demand_std,
                lead,
                lead_time_std,
                ss,
                rop_temp,
                order_quantity,
                holding_cost,
                shortage_cost,
                simulation_days,
                min(simulations, 1000),
                seed
            )

            records.append(
                {
                    "Average Lead Time": lead,
                    "Safety Stock": ss,
                    "Reorder Point": rop_temp,
                    "Stockout Probability":
                        temp_results[
                            "Stockout Probability"
                        ].mean(),
                    "Total Cost":
                        temp_results[
                            "Total Cost"
                        ].mean()
                }
            )

        lead_df = pd.DataFrame(records)

        st.dataframe(
            lead_df.round(2),
            use_container_width=True,
            hide_index=True
        )

        fig = px.line(
            lead_df,
            x="Average Lead Time",
            y="Reorder Point",
            markers=True,
            title="Lead Time vs Reorder Point"
        )

        fig.update_layout(
            xaxis_title="Average Lead Time (days)",
            yaxis_title="Reorder Point (units)",
            height=450
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

    # ------------------------------------------------------------
    # LEAD TIME VARIABILITY
    # ------------------------------------------------------------

    else:

        lead_std_values = [
            0,
            0.5,
            1,
            1.5,
            2,
            3,
            4
        ]

        records = []

        for lead_std in lead_std_values:

            ss, sigma, z_value_used = calculate_safety_stock(
                avg_daily_demand,
                daily_demand_std,
                avg_lead_time,
                lead_std,
                service_level
            )

            rop_temp, _ = calculate_rop(
                avg_daily_demand,
                avg_lead_time,
                ss
            )

            (
                temp_results,
                _,
                _,
                _,
                _,
                _,
                _
            ) = run_inventory_simulation(
                avg_daily_demand,
                daily_demand_std,
                avg_lead_time,
                lead_std,
                ss,
                rop_temp,
                order_quantity,
                holding_cost,
                shortage_cost,
                simulation_days,
                min(simulations, 1000),
                seed
            )

            records.append(
                {
                    "Lead-Time SD": lead_std,
                    "Safety Stock": ss,
                    "Reorder Point": rop_temp,
                    "Stockout Probability":
                        temp_results[
                            "Stockout Probability"
                        ].mean(),
                    "Total Cost":
                        temp_results[
                            "Total Cost"
                        ].mean()
                }
            )

        lead_std_df = pd.DataFrame(records)

        st.dataframe(
            lead_std_df.round(2),
            use_container_width=True,
            hide_index=True
        )

        fig = px.line(
            lead_std_df,
            x="Lead-Time SD",
            y="Safety Stock",
            markers=True,
            title="Lead-Time Variability vs Safety Stock"
        )

        fig.update_layout(
            xaxis_title="Lead-Time Standard Deviation",
            yaxis_title="Safety Stock",
            height=450
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )


# ================================================================
# TAB 6 — POLICY OPTIMIZATION
# ================================================================

with tabs[5]:

    st.header("🎯 Find the Best Safety Stock")

    st.write(
        """
        This experiment tests multiple safety-stock policies and estimates
        the expected inventory cost and stockout risk associated with each.
        """
    )

    optimization_step = st.slider(
        "Safety-stock increment",
        min_value=5,
        max_value=50,
        value=10,
        step=5
    )

    max_safety_stock = st.slider(
        "Maximum safety stock to test",
        min_value=50,
        max_value=1000,
        value=400,
        step=50
    )

    optimization_simulations = st.slider(
        "Simulations per policy",
        min_value=100,
        max_value=3000,
        value=500,
        step=100
    )

    if st.button(
        "🔎 Optimize Safety Stock",
        type="primary"
    ):

        safety_stock_values = np.arange(
            0,
            max_safety_stock + optimization_step,
            optimization_step
        )

        with st.spinner(
            "Testing safety-stock policies..."
        ):

            optimization_df = evaluate_safety_stock_levels(
                avg_daily_demand=avg_daily_demand,
                daily_demand_std=daily_demand_std,
                avg_lead_time=avg_lead_time,
                lead_time_std=lead_time_std,
                base_rop=rop,
                order_quantity=order_quantity,
                holding_cost=holding_cost,
                shortage_cost=shortage_cost,
                simulation_days=simulation_days,
                simulations=optimization_simulations,
                safety_stock_values=safety_stock_values,
                seed=seed
            )

        st.session_state[
            "optimization_df"
        ] = optimization_df

    if "optimization_df" in st.session_state:

        optimization_df = st.session_state[
            "optimization_df"
        ]

        # --------------------------------------------------------
        # MINIMUM COST
        # --------------------------------------------------------

        min_cost_row = optimization_df.loc[
            optimization_df["Total Cost"].idxmin()
        ]

        st.success(
            f"""
            **Cost-optimal safety stock:**
            {min_cost_row["Safety Stock"]:.0f} units

            **Expected total cost:**
            ${min_cost_row["Total Cost"]:,.0f}

            **Expected stockout probability:**
            {min_cost_row["Stockout Probability"]:.2f}%

            **Expected service level:**
            {min_cost_row["Service Level"]:.2f}%
            """
        )

        st.subheader(
            "Safety Stock vs Total Expected Cost"
        )

        fig = px.line(
            optimization_df,
            x="Safety Stock",
            y="Total Cost",
            markers=True,
            title="Safety Stock vs Expected Total Cost"
        )

        fig.add_vline(
            x=min_cost_row["Safety Stock"],
            line_dash="dash",
            annotation_text="Cost-optimal SS"
        )

        fig.update_layout(
            xaxis_title="Safety Stock (units)",
            yaxis_title="Expected Total Cost ($)",
            height=500
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

        st.subheader(
            "Safety Stock vs Stockout Probability"
        )

        fig = px.line(
            optimization_df,
            x="Safety Stock",
            y="Stockout Probability",
            markers=True,
            title="Safety Stock vs Stockout Risk"
        )

        fig.update_layout(
            xaxis_title="Safety Stock (units)",
            yaxis_title="Stockout Probability (%)",
            height=500
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

        st.subheader(
            "Safety Stock vs Service Level"
        )

        fig = px.line(
            optimization_df,
            x="Safety Stock",
            y="Service Level",
            markers=True,
            title="Safety Stock vs Achieved Service Level"
        )

        fig.add_hline(
            y=service_level_percent,
            line_dash="dash",
            annotation_text="Target"
        )

        fig.update_layout(
            xaxis_title="Safety Stock (units)",
            yaxis_title="Service Level (%)",
            height=500
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

        # --------------------------------------------------------
        # SERVICE-CONSTRAINED OPTIMUM
        # --------------------------------------------------------

        feasible = optimization_df[
            optimization_df["Service Level"]
            >= service_level_percent
        ]

        if len(feasible) > 0:

            constrained = feasible.loc[
                feasible["Total Cost"].idxmin()
            ]

            st.info(
                f"""
                **Best policy meeting the {service_level_percent:.1f}%
                service-level requirement:**

                Safety Stock = **{constrained["Safety Stock"]:.0f} units**

                Reorder Point = **{constrained["Reorder Point"]:.0f} units**

                Expected Service Level =
                **{constrained["Service Level"]:.2f}%**

                Expected Total Cost =
                **${constrained["Total Cost"]:,.0f}**
                """
            )

        # --------------------------------------------------------
        # COST-RISK FRONTIER
        # --------------------------------------------------------

        st.subheader(
            "Cost–Risk Trade-off"
        )

        fig = px.scatter(
            optimization_df,
            x="Stockout Probability",
            y="Total Cost",
            size="Safety Stock",
            color="Safety Stock",
            hover_data=[
                "Service Level",
                "Reorder Point",
                "Expected Shortage"
            ],
            title="Inventory Cost vs Stockout Risk"
        )

        fig.update_layout(
            xaxis_title="Stockout Probability (%)",
            yaxis_title="Expected Total Cost ($)",
            height=550
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

        st.subheader(
            "Optimization Results"
        )

        st.dataframe(
            optimization_df.round(2),
            use_container_width=True,
            hide_index=True
        )

        st.download_button(
            "⬇️ Download Optimization Results",
            optimization_df.to_csv(index=False),
            file_name="safety_stock_optimization.csv",
            mime="text/csv"
        )


# ================================================================
# TAB 7 — POLICY COMPARISON
# ================================================================

with tabs[6]:

    st.header("📊 Inventory Policy Comparison")

    st.write(
        """
        Compare alternative safety-stock policies. This is useful for
        classroom exercises where different teams are assigned different
        service-level targets.
        """
    )

    policy_values = st.multiselect(
        "Select safety-stock policies",
        options=list(
            range(
                0,
                501,
                25
            )
        ),
        default=[
            50,
            100,
            150,
            200,
            250
        ]
    )

    comparison_simulations = st.slider(
        "Number of Simulations",
        100,
        5000,
        500,
        step=100,
        key="comparison_simulations_slider"
    )

    if st.button(
        "📊 Compare Policies",
        type="primary"
    ):

        comparison_df = evaluate_safety_stock_levels(
            avg_daily_demand=avg_daily_demand,
            daily_demand_std=daily_demand_std,
            avg_lead_time=avg_lead_time,
            lead_time_std=lead_time_std,
            base_rop=rop,
            order_quantity=order_quantity,
            holding_cost=holding_cost,
            shortage_cost=shortage_cost,
            simulation_days=simulation_days,
            simulations=comparison_simulations,
            safety_stock_values=policy_values,
            seed=seed
        )

        st.session_state[
            "comparison_df"
        ] = comparison_df

    if "comparison_df" in st.session_state:

        comparison_df = st.session_state[
            "comparison_df"
        ]

        st.subheader(
            "Policy Performance Table"
        )

        st.dataframe(
            comparison_df.round(2),
            use_container_width=True,
            hide_index=True
        )

        # --------------------------------------------------------
        # SERVICE LEVEL COMPARISON
        # --------------------------------------------------------

        fig = px.bar(
            comparison_df,
            x="Safety Stock",
            y="Service Level",
            title="Safety Stock vs Achieved Service Level"
        )

        fig.add_hline(
            y=service_level_percent,
            line_dash="dash",
            annotation_text="Target"
        )

        fig.update_layout(
            yaxis_title="Service Level (%)",
            height=450
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

        # --------------------------------------------------------
        # STOCKOUT RISK
        # --------------------------------------------------------

        fig = px.bar(
            comparison_df,
            x="Safety Stock",
            y="Stockout Probability",
            title="Safety Stock vs Stockout Probability"
        )

        fig.update_layout(
            yaxis_title="Stockout Probability (%)",
            height=450
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

        # --------------------------------------------------------
        # TOTAL COST
        # --------------------------------------------------------

        fig = px.bar(
            comparison_df,
            x="Safety Stock",
            y="Total Cost",
            title="Safety Stock vs Expected Total Cost"
        )

        fig.update_layout(
            yaxis_title="Expected Total Cost ($)",
            height=450
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

        # --------------------------------------------------------
        # HOLDING VS SHORTAGE COST
        # --------------------------------------------------------

        cost_long = comparison_df[
            [
                "Safety Stock",
                "Holding Cost",
                "Shortage Cost"
            ]
        ].melt(
            id_vars="Safety Stock",
            var_name="Cost Type",
            value_name="Cost"
        )

        fig = px.bar(
            cost_long,
            x="Safety Stock",
            y="Cost",
            color="Cost Type",
            barmode="stack",
            title="Holding Cost vs Shortage Cost"
        )

        fig.update_layout(
            yaxis_title="Expected Cost ($)",
            height=500
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )


# ================================================================
# TAB 8 — LEARNING NOTES
# ================================================================

with tabs[7]:

    st.header("🎓 Learning Notes")

    st.subheader(
        "1. Lead-Time Demand"
    )

    st.latex(
        r"""
        D_{LT}=D\times L
        """
    )

    st.write(
        """
        Lead-time demand is the expected quantity demanded while waiting
        for a replenishment order to arrive.
        """
    )

    st.subheader(
        "2. Safety Stock"
    )

    st.latex(
        r"""
        SS=z\sigma_{DLT}
        """
    )

    st.write(
        """
        Safety stock protects the organization against uncertainty in demand
        and replenishment lead time.
        """
    )

    st.subheader(
        "3. Reorder Point"
    )

    st.latex(
        r"""
        ROP=DLT+SS
        """
    )

    st.write(
        """
        When inventory position reaches the reorder point, a replenishment
        order is triggered.
        """
    )

    st.subheader(
        "4. Lead-Time Demand Variability"
    )

    st.latex(
        r"""
        \sigma_{DLT}
        =
        \sqrt{
        L\sigma_D^2+
        D^2\sigma_L^2
        }
        """
    )

    st.write(
        """
        This model incorporates both demand variability and lead-time
        variability.
        """
    )

    st.subheader(
        "5. EOQ"
    )

    st.latex(
        r"""
        EOQ=\sqrt{\frac{2DS}{H}}
        """
    )

    st.write(
        """
        EOQ determines an economically attractive replenishment quantity
        based on annual demand, ordering cost and holding cost.
        """
    )

    st.subheader(
        "6. The Inventory Trade-off"
    )

    st.markdown(
        """
        ### Lower Safety Stock

        **Advantages**

        - Lower holding cost
        - Lower capital tied up in inventory

        **Disadvantages**

        - Higher stockout risk
        - Higher expected shortage
        - Potentially lower customer service

        ---

        ### Higher Safety Stock

        **Advantages**

        - Lower stockout risk
        - Higher customer service
        - Greater protection against uncertainty

        **Disadvantages**

        - Higher holding cost
        - More capital tied up
        - Greater inventory exposure
        """
    )

    st.subheader(
        "7. Key Managerial Insight"
    )

    st.success(
        """
        Safety stock should not automatically be maximized.

        The objective is to find a sensible balance between the cost of
        carrying inventory and the cost/risk of running out of inventory.
        """
    )

    st.subheader(
        "8. Important Classroom Question"
    )

    st.info(
        """
        If increasing the target service level from 95% to 99% requires
        substantially more inventory, is the additional inventory
        economically justified?
        """
    )

    st.subheader(
        "9. Another Important Question"
    )

    st.info(
        """
        If a company can reduce supplier lead-time variability, should it
        invest in improving supplier reliability instead of simply increasing
        safety stock?
        """
    )


# ================================================================
# MONTE CARLO PERCENTILE ANALYSIS
# ================================================================

st.markdown(
    '<div class="section-title">📊 Monte Carlo Risk Percentiles</div>',
    unsafe_allow_html=True
)

percentile_table = pd.DataFrame(
    {
        "Metric": [
            "Average Inventory",
            "Total Shortage",
            "Stockout Probability",
            "Total Cost"
        ],
        "P5": [
            np.percentile(
                results_df["Average Inventory"],
                5
            ),
            np.percentile(
                results_df["Total Shortage"],
                5
            ),
            np.percentile(
                results_df["Stockout Probability"],
                5
            ),
            np.percentile(
                results_df["Total Cost"],
                5
            )
        ],
        "Median": [
            np.percentile(
                results_df["Average Inventory"],
                50
            ),
            np.percentile(
                results_df["Total Shortage"],
                50
            ),
            np.percentile(
                results_df["Stockout Probability"],
                50
            ),
            np.percentile(
                results_df["Total Cost"],
                50
            )
        ],
        "P95": [
            np.percentile(
                results_df["Average Inventory"],
                95
            ),
            np.percentile(
                results_df["Total Shortage"],
                95
            ),
            np.percentile(
                results_df["Stockout Probability"],
                95
            ),
            np.percentile(
                results_df["Total Cost"],
                95
            )
        ]
    }
)

st.dataframe(
    percentile_table.round(2),
    use_container_width=True,
    hide_index=True
)


# ================================================================
# FINAL MANAGERIAL INTERPRETATION
# ================================================================

st.markdown(
    '<div class="section-title">🧠 Managerial Interpretation</div>',
    unsafe_allow_html=True
)

if expected_stockout_probability < 1:

    risk_message = (
        "The simulated policy provides relatively strong protection "
        "against stockouts."
    )

elif expected_stockout_probability < 5:

    risk_message = (
        "The simulated policy provides moderate protection, but "
        "occasional stockouts remain."
    )

else:

    risk_message = (
        "The simulated policy has relatively high stockout exposure. "
        "Management may need additional safety stock, lower lead time, "
        "or another risk-mitigation strategy."
    )

st.write(risk_message)


if expected_shortage > 0:

    st.warning(
        f"""
        The simulation produces an expected shortage of approximately
        **{expected_shortage:,.1f} units** over the simulation horizon.

        Increasing safety stock, reducing demand variability, reducing
        lead-time variability, or improving replenishment responsiveness
        could reduce this risk.
        """
    )

else:

    st.success(
        "No meaningful shortage was observed under the current simulated policy."
    )


# ================================================================
# DOWNLOAD COMPLETE MONTE CARLO RESULTS
# ================================================================

st.markdown(
    '<div class="section-title">⬇️ Export Results</div>',
    unsafe_allow_html=True
)

st.download_button(
    "Download Complete Monte Carlo Results",
    results_df.to_csv(index=False),
    file_name="inventory_monte_carlo_results.csv",
    mime="text/csv"
)


# ================================================================
# FOOTER
# ================================================================

st.markdown("---")

st.markdown(
    """
    **Inventory Optimization & Safety Stock Simulator**

    Designed for teaching and experimentation in Supply Chain Management,
    Operations Management, Inventory Management and Supply Chain Analytics.

    **Core idea:**  
    *Inventory is a buffer against uncertainty — but that buffer has a cost.*
    """
)