import streamlit as st
import time
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from stable_baselines3 import PPO
from grid_env import SmartGridEnv
from gnn_policy import get_gnn_policy_kwargs

# Page configurations for a sleek, widescreen layout
st.set_page_config(page_title="Industrial AI Smart Grid", layout="wide", initial_sidebar_state="expanded")

# Modern UI Styling Override
st.markdown("""
    <style>
    .metric-card {
        background-color: #1e2430;
        padding: 20px;
        border-radius: 12px;
        border-left: 5px solid #00fff0;
        box-shadow: 2px 2px 10px rgba(0,0,0,0.3);
    }
    .metric-card-warn {
        background-color: #1e2430;
        padding: 20px;
        border-radius: 12px;
        border-left: 5px solid #ff9f43;
        box-shadow: 2px 2px 10px rgba(0,0,0,0.3);
    }
    .metric-card-green {
        background-color: #1e2430;
        padding: 20px;
        border-radius: 12px;
        border-left: 5px solid #23d5ab;
        box-shadow: 2px 2px 10px rgba(0,0,0,0.3);
    }
    .metric-card-purple {
        background-color: #1e2430;
        padding: 20px;
        border-radius: 12px;
        border-left: 5px solid #a29bfe;
        box-shadow: 2px 2px 10px rgba(0,0,0,0.3);
    }
    .main-title {
        font-size: 32px;
        font-weight: 800;
        color: #ffffff;
        margin-bottom: 5px;
    }
    .subtitle {
        font-size: 16px;
        color: #a0aec0;
        margin-bottom: 25px;
    }
    .section-header {
        font-size: 20px;
        font-weight: 700;
        color: #e2e8f0;
        margin-top: 15px;
        margin-bottom: 10px;
        border-bottom: 2px solid #2d3748;
        padding-bottom: 5px;
    }
    </style>
""", unsafe_allow_html=True)

# Sidebar Control Console
with st.sidebar:
    st.markdown("### ⚡ **Control Console**")
    st.write("Configure the RL deployment settings.")
    
    # Policy selection
    policy_type = st.selectbox(
        "🧠 Policy Architecture",
        ["GNN (Graph Attention Network)", "MLP (Standard Feedforward)"],
        help="GNN models grid components as a relational graph with attention-based message passing. MLP uses a standard fully-connected network."
    )
    use_gnn = policy_type.startswith("GNN")
    
    # Allows presentation flexibility
    training_steps = st.slider("RL Training Steps", min_value=5000, max_value=50000, value=20000, step=5000)
    sim_speed = st.slider("Simulation Step Delay (s)", min_value=0.1, max_value=1.5, value=0.3, step=0.1)
    house_load = st.number_input("Average House Load (kW)", min_value=1.0, max_value=20.0, value=5.0, step=0.5)
    
    st.divider()
    st.markdown("### 📊 **Display Options**")
    show_weather_chart = st.checkbox("Show Weather & Environment", value=True)
    show_grid_health = st.checkbox("Show Grid Health Monitor", value=True)
    show_summary = st.checkbox("Show Post-Run Analytics", value=True)
    
    st.divider()
    if use_gnn:
        st.success("🔬 **GNN Mode:** The 10 observation features are modelled as 5 graph nodes (Battery, Market, Solar, Weather, GridHealth) with 6 bidirectional edges. 2 rounds of GAT message passing capture relational dependencies.")
    else:
        st.info("💡 **MLP Mode:** Standard fully-connected policy. Fast to train, but does not capture relational structure between grid subsystems.")

# Header Section
policy_label = "GNN-GAT" if use_gnn else "MLP"
st.markdown('<div class="main-title">⚡ Enterprise Smart Grid Dispatch Engine</div>', unsafe_allow_html=True)
st.markdown(f'<div class="subtitle">Reinforcement Learning (PPO + {policy_label}) Asset Management Optimization — 10-Feature Observation Space</div>', unsafe_allow_html=True)

# Background Training Session
@st.cache_resource
def train_agent(steps, _use_gnn):
    env = SmartGridEnv()
    policy_kwargs = get_gnn_policy_kwargs(features_dim=64) if _use_gnn else {}
    model = PPO("MlpPolicy", env, verbose=0, learning_rate=0.0005, gamma=0.99,
                policy_kwargs=policy_kwargs)
    model.learn(total_timesteps=steps) 
    return model, env

# Training visual feedback
status_msg = "🧠 Training GNN-GAT Policy (Graph Attention Network)..." if use_gnn else "🧠 Training MLP Policy..."
with st.status(status_msg, expanded=True) as status:
    model, env = train_agent(training_steps, use_gnn)
    done_msg = f"🤖 {policy_label} Policy Trained & Operational!" 
    status.update(label=done_msg, state="complete", expanded=False)

# Big Launch Button
if st.button("▶️ Initialize Live Dispatch Operations", type="primary", use_container_width=True):
    obs, _ = env.reset()
    
    # ═══════════════════════════════════════════════════
    # ROW 1: Core KPI Readouts (SoC, Price, Solar, Savings)
    # ═══════════════════════════════════════════════════
    st.markdown('<div class="section-header">🎯 Core Operational Metrics</div>', unsafe_allow_html=True)
    kpi_col1, kpi_col2, kpi_col3, kpi_col4 = st.columns(4)
    with kpi_col1:
        st.markdown('<div class="metric-card">', unsafe_allow_html=True)
        m_soc = st.empty()
        st.markdown('</div>', unsafe_allow_html=True)
    with kpi_col2:
        st.markdown('<div class="metric-card">', unsafe_allow_html=True)
        m_price = st.empty()
        st.markdown('</div>', unsafe_allow_html=True)
    with kpi_col3:
        st.markdown('<div class="metric-card">', unsafe_allow_html=True)
        m_solar = st.empty()
        st.markdown('</div>', unsafe_allow_html=True)
    with kpi_col4:
        st.markdown('<div class="metric-card-green">', unsafe_allow_html=True)
        m_savings = st.empty()
        st.markdown('</div>', unsafe_allow_html=True)

    # ═══════════════════════════════════════════════════
    # ROW 2: Extended KPIs (Temp, Wind, Voltage, Frequency, Carbon)
    # ═══════════════════════════════════════════════════
    st.markdown('<div class="section-header">🌡️ Environmental & Grid Health Indicators</div>', unsafe_allow_html=True)
    kpi2_col1, kpi2_col2, kpi2_col3, kpi2_col4, kpi2_col5 = st.columns(5)
    with kpi2_col1:
        st.markdown('<div class="metric-card-warn">', unsafe_allow_html=True)
        m_temp = st.empty()
        st.markdown('</div>', unsafe_allow_html=True)
    with kpi2_col2:
        st.markdown('<div class="metric-card-warn">', unsafe_allow_html=True)
        m_wind = st.empty()
        st.markdown('</div>', unsafe_allow_html=True)
    with kpi2_col3:
        st.markdown('<div class="metric-card-purple">', unsafe_allow_html=True)
        m_voltage = st.empty()
        st.markdown('</div>', unsafe_allow_html=True)
    with kpi2_col4:
        st.markdown('<div class="metric-card-purple">', unsafe_allow_html=True)
        m_frequency = st.empty()
        st.markdown('</div>', unsafe_allow_html=True)
    with kpi2_col5:
        st.markdown('<div class="metric-card-green">', unsafe_allow_html=True)
        m_carbon = st.empty()
        st.markdown('</div>', unsafe_allow_html=True)
    
    st.write("")  # Spacing

    # ═══════════════════════════════════════════════════
    # CHART ROW 1: System Dynamics + AI Dispatch Commands
    # ═══════════════════════════════════════════════════
    chart_col1, chart_col2 = st.columns([3, 2])
    with chart_col1:
        chart1_placeholder = st.empty()
    with chart_col2:
        chart2_placeholder = st.empty()
    
    # ═══════════════════════════════════════════════════
    # CHART ROW 2: Weather/Environment + Grid Health
    # ═══════════════════════════════════════════════════
    chart_col3, chart_col4 = st.columns([1, 1])
    with chart_col3:
        chart3_placeholder = st.empty()
    with chart_col4:
        chart4_placeholder = st.empty()
    
    # Summary placeholder (after simulation completes)
    summary_placeholder = st.empty()

    # ═══════════════════════════════════════════════════
    # Analysis Logs Arrays
    # ═══════════════════════════════════════════════════
    hours = []
    soc_hist, price_hist, action_hist, solar_hist = [], [], [], []
    temp_hist, wind_hist, voltage_hist, freq_hist, carbon_hist = [], [], [], [], []
    reward_hist = []
    total_baseline_cost, total_ai_cost = 0.0, 0.0

    # ═══════════════════════════════════════════════════
    # Simulation Execution Loop (24-hour dispatch)
    # ═══════════════════════════════════════════════════
    for h in range(24):
        action, _ = model.predict(obs, deterministic=True)
        obs, reward, terminated, truncated, _ = env.step(action)
        
        # Parse all 10 observation features
        current_soc = float(obs[0]) * 100
        current_price = float(obs[1])
        current_solar = float(obs[4])
        current_temp = float(obs[5])
        current_wind = float(obs[6])
        current_voltage = float(obs[7])
        current_freq = float(obs[8])
        current_carbon = float(obs[9])
        act = float(action[0])
        
        # Financial Baseline Math Core
        net_baseline_draw = max(0, house_load - current_solar)
        total_baseline_cost += (net_baseline_draw * (current_price / 100.0))
        
        battery_kw_flow = act * 15.0  # Scaled back to physical capacity limits
        net_ai_draw = max(0, house_load - current_solar + battery_kw_flow)
        total_ai_cost += (net_ai_draw * (current_price / 100.0))
        net_savings = total_baseline_cost - total_ai_cost

        # ─── Inject Data Values Live Into KPI Widgets ───
        m_soc.metric(label="🔋 Battery SoC", value=f"{current_soc:.1f} %")
        m_price.metric(label="💰 Market Tariff", value=f"${current_price:.2f}/kWh")
        m_solar.metric(label="☀️ Solar Output", value=f"{current_solar:.1f} kW")
        m_savings.metric(label="📈 Net Savings", value=f"${net_savings:.2f}")
        m_temp.metric(label="🌡️ Temperature", value=f"{current_temp:.1f} °C")
        m_wind.metric(label="💨 Wind Speed", value=f"{current_wind:.1f} m/s")
        m_voltage.metric(label="⚡ Voltage", value=f"{current_voltage:.3f} p.u.")
        m_frequency.metric(label="🔄 Frequency", value=f"{current_freq:.2f} Hz")
        m_carbon.metric(label="🌿 Carbon Intensity", value=f"{current_carbon:.0f} g/kWh")

        # ─── Sync values for chart pipelines ───
        hours.append(f"{h:02d}:00")
        soc_hist.append(current_soc)
        price_hist.append(current_price)
        action_hist.append(battery_kw_flow)
        solar_hist.append(current_solar)
        temp_hist.append(current_temp)
        wind_hist.append(current_wind)
        voltage_hist.append(current_voltage)
        freq_hist.append(current_freq)
        carbon_hist.append(current_carbon)
        reward_hist.append(float(reward))

        # ─── CHART 1: System Dynamics Matrix ───
        fig1 = go.Figure()
        fig1.add_trace(go.Scatter(x=hours, y=price_hist, name="Tariff ($/kWh)",
                                  line=dict(color='#ff4b4b', width=3)))
        fig1.add_trace(go.Scatter(x=hours, y=soc_hist, name="Battery SoC (%)",
                                  line=dict(color='#00fff0', width=3, dash='dash')))
        fig1.add_trace(go.Scatter(x=hours, y=solar_hist, name="Solar Gen (kW)",
                                  fill='tozeroy', line=dict(color='#ffdc00', width=1)))
        fig1.update_layout(
            title="📊 System Dynamics Matrix",
            template="plotly_dark",
            xaxis=dict(title="Timeline", range=[0, 23]),
            yaxis=dict(title="Value", range=[0, 110]),
            margin=dict(l=20, r=20, t=40, b=20),
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
            height=350
        )
        chart1_placeholder.plotly_chart(fig1, use_container_width=True)

        # ─── CHART 2: AI Dispatch Commands ───
        bar_colors = ['#23d5ab' if x >= 0 else '#ff7675' for x in action_hist]
        fig2 = go.Figure()
        fig2.add_trace(go.Bar(x=hours, y=action_hist, marker_color=bar_colors,
                              name="Battery Dispatch"))
        fig2.update_layout(
            title="⚙️ AI Dispatch Commands (kW)",
            template="plotly_dark",
            xaxis=dict(title="Timeline"),
            yaxis=dict(title="Charge(+) / Discharge(-)", range=[-16, 16]),
            margin=dict(l=20, r=20, t=40, b=20),
            height=350
        )
        chart2_placeholder.plotly_chart(fig2, use_container_width=True)

        # ─── CHART 3: Weather & Environment ───
        if show_weather_chart:
            fig3 = make_subplots(specs=[[{"secondary_y": True}]])
            fig3.add_trace(
                go.Scatter(x=hours, y=temp_hist, name="Temperature (°C)",
                           line=dict(color='#ff9f43', width=2.5),
                           fill='tozeroy', fillcolor='rgba(255,159,67,0.1)'),
                secondary_y=False
            )
            fig3.add_trace(
                go.Scatter(x=hours, y=wind_hist, name="Wind Speed (m/s)",
                           line=dict(color='#74b9ff', width=2.5, dash='dot')),
                secondary_y=False
            )
            fig3.add_trace(
                go.Bar(x=hours, y=carbon_hist, name="Carbon (g/kWh)",
                       marker_color='rgba(106,176,76,0.6)', opacity=0.5),
                secondary_y=True
            )
            fig3.update_layout(
                title="🌤️ Weather & Carbon Intensity",
                template="plotly_dark",
                margin=dict(l=20, r=20, t=40, b=20),
                legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
                height=350
            )
            fig3.update_yaxes(title_text="Temp (°C) / Wind (m/s)", secondary_y=False)
            fig3.update_yaxes(title_text="Carbon (g/kWh)", secondary_y=True)
            chart3_placeholder.plotly_chart(fig3, use_container_width=True)

        # ─── CHART 4: Grid Health Monitor ───
        if show_grid_health:
            fig4 = make_subplots(specs=[[{"secondary_y": True}]])
            fig4.add_trace(
                go.Scatter(x=hours, y=voltage_hist, name="Voltage (p.u.)",
                           line=dict(color='#a29bfe', width=2.5),
                           mode='lines+markers', marker=dict(size=5)),
                secondary_y=False
            )
            # Add voltage safe-band shading
            fig4.add_hrect(y0=0.95, y1=1.05, line_width=0, fillcolor="rgba(162,155,254,0.08)",
                           secondary_y=False)
            fig4.add_hline(y=1.0, line_dash="dash", line_color="rgba(162,155,254,0.4)",
                           annotation_text="Nominal", secondary_y=False)
            fig4.add_trace(
                go.Scatter(x=hours, y=freq_hist, name="Frequency (Hz)",
                           line=dict(color='#fd79a8', width=2.5, dash='dash'),
                           mode='lines+markers', marker=dict(size=5)),
                secondary_y=True
            )
            # Add frequency safe-band annotation
            fig4.add_hline(y=50.0, line_dash="dash", line_color="rgba(253,121,168,0.4)",
                           annotation_text="50 Hz Nom.", secondary_y=True)
            fig4.update_layout(
                title="🔌 Grid Health Monitor",
                template="plotly_dark",
                margin=dict(l=20, r=20, t=40, b=20),
                legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
                height=350
            )
            fig4.update_yaxes(title_text="Voltage (p.u.)", range=[0.88, 1.12], secondary_y=False)
            fig4.update_yaxes(title_text="Frequency (Hz)", range=[48.8, 51.2], secondary_y=True)
            chart4_placeholder.plotly_chart(fig4, use_container_width=True)

        time.sleep(sim_speed)

    # ═══════════════════════════════════════════════════
    # POST-SIMULATION: Summary Analytics
    # ═══════════════════════════════════════════════════
    st.balloons()
    st.success(f"🏆 Dispatch Complete! Net savings of ${net_savings:.2f} vs. passive baseline over 24 hours.")

    if show_summary:
        st.markdown('<div class="section-header">📋 Post-Dispatch Analytics Summary</div>', unsafe_allow_html=True)
        
        tab1, tab2, tab3 = st.tabs(["💰 Financial Report", "🌍 Environmental Impact", "📈 Performance Curves"])
        
        with tab1:
            fin_col1, fin_col2, fin_col3, fin_col4 = st.columns(4)
            fin_col1.metric("Baseline Cost", f"${total_baseline_cost:.2f}")
            fin_col2.metric("AI-Optimised Cost", f"${total_ai_cost:.2f}")
            fin_col3.metric("Total Savings", f"${net_savings:.2f}")
            pct_savings = ((net_savings / total_baseline_cost) * 100) if total_baseline_cost > 0 else 0
            fin_col4.metric("Savings %", f"{pct_savings:.1f}%")

            # Cost comparison bar
            fig_cost = go.Figure()
            fig_cost.add_trace(go.Bar(x=["Baseline (No AI)"], y=[total_baseline_cost],
                                      marker_color='#ff7675', name="Baseline"))
            fig_cost.add_trace(go.Bar(x=["AI-Optimised"], y=[total_ai_cost],
                                      marker_color='#23d5ab', name="AI"))
            fig_cost.update_layout(title="Cost Comparison", template="plotly_dark",
                                   barmode='group', height=300,
                                   margin=dict(l=20, r=20, t=40, b=20))
            st.plotly_chart(fig_cost, use_container_width=True)
        
        with tab2:
            env_col1, env_col2, env_col3 = st.columns(3)
            avg_carbon = np.mean(carbon_hist) if carbon_hist else 0
            total_carbon_saved = avg_carbon * net_savings * 0.01  # simplified metric
            env_col1.metric("Avg Carbon Intensity", f"{avg_carbon:.0f} g/kWh")
            env_col2.metric("Avg Temperature", f"{np.mean(temp_hist):.1f} °C")
            env_col3.metric("Avg Wind Speed", f"{np.mean(wind_hist):.1f} m/s")

            # Carbon intensity over time
            fig_carbon = go.Figure()
            fig_carbon.add_trace(go.Scatter(x=hours, y=carbon_hist, name="Carbon Intensity",
                                            fill='tozeroy', line=dict(color='#6ab04c', width=2),
                                            fillcolor='rgba(106,176,76,0.2)'))
            fig_carbon.update_layout(title="🌿 Carbon Intensity Profile (24h)",
                                     template="plotly_dark", height=300,
                                     xaxis=dict(title="Hour"),
                                     yaxis=dict(title="g CO₂/kWh"),
                                     margin=dict(l=20, r=20, t=40, b=20))
            st.plotly_chart(fig_carbon, use_container_width=True)

        with tab3:
            # Cumulative reward curve
            cum_rewards = np.cumsum(reward_hist)
            fig_reward = go.Figure()
            fig_reward.add_trace(go.Scatter(x=hours, y=cum_rewards.tolist(),
                                            name="Cumulative Reward",
                                            line=dict(color='#00fff0', width=3),
                                            fill='tozeroy', fillcolor='rgba(0,255,240,0.08)'))
            fig_reward.add_trace(go.Scatter(x=hours, y=reward_hist,
                                            name="Step Reward",
                                            line=dict(color='#ffeaa7', width=1.5, dash='dot')))
            fig_reward.update_layout(title="🧠 Agent Reward Trajectory",
                                     template="plotly_dark", height=350,
                                     xaxis=dict(title="Hour"),
                                     yaxis=dict(title="Reward"),
                                     legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
                                     margin=dict(l=20, r=20, t=40, b=20))
            st.plotly_chart(fig_reward, use_container_width=True)

            # Voltage & Frequency deviation summary
            voltage_dev = [abs(v - 1.0) for v in voltage_hist]
            freq_dev = [abs(f - 50.0) for f in freq_hist]
            dev_col1, dev_col2 = st.columns(2)
            dev_col1.metric("Max Voltage Deviation", f"{max(voltage_dev):.4f} p.u.")
            dev_col2.metric("Max Frequency Deviation", f"{max(freq_dev):.3f} Hz")

        # Raw data download
        st.markdown('<div class="section-header">📥 Export Simulation Data</div>', unsafe_allow_html=True)
        df_export = pd.DataFrame({
            "Hour": hours, "SoC (%)": soc_hist, "Price ($/kWh)": price_hist,
            "Solar (kW)": solar_hist, "Dispatch (kW)": action_hist,
            "Temperature (°C)": temp_hist, "Wind (m/s)": wind_hist,
            "Voltage (p.u.)": voltage_hist, "Frequency (Hz)": freq_hist,
            "Carbon (g/kWh)": carbon_hist, "Reward": reward_hist
        })
        st.dataframe(df_export, use_container_width=True, height=200)
        st.download_button(
            label="⬇️ Download CSV Report",
            data=df_export.to_csv(index=False).encode('utf-8'),
            file_name="dispatch_simulation_results.csv",
            mime="text/csv"
        )
