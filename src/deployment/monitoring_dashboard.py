"""
Real-time monitoring dashboard for narrative analysis system.
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
from datetime import datetime, timedelta
from typing import List
import time
import json
import psutil
import GPUtil
from pathlib import Path
import sqlite3
import threading
from collections import deque
import asyncio

class SystemMonitor:
    """System monitoring and metrics collection."""
    
    def __init__(self):
        self.metrics_history = {
            'cpu': deque(maxlen=1000),
            'memory': deque(maxlen=1000),
            'disk': deque(maxlen=1000),
            'network': deque(maxlen=1000),
            'gpu': deque(maxlen=1000),
            'requests': deque(maxlen=1000),
            'response_time': deque(maxlen=1000),
            'errors': deque(maxlen=1000)
        }
        
        self.start_time = datetime.now()
        self.total_requests = 0
        self.total_errors = 0
        
        # Initialize database
        self.db_path = Path("monitoring.db")
        self.init_database()
        
        # Start monitoring thread
        self.monitoring_active = True
        self.monitor_thread = threading.Thread(target=self._monitoring_loop)
        self.monitor_thread.daemon = True
        self.monitor_thread.start()
    
    def init_database(self):
        """Initialize monitoring database."""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        # Create tables
        cursor.execute('''
        CREATE TABLE IF NOT EXISTS system_metrics (
            timestamp DATETIME PRIMARY KEY,
            cpu_percent REAL,
            memory_percent REAL,
            disk_percent REAL,
            network_sent REAL,
            network_recv REAL,
            gpu_utilization REAL,
            gpu_memory REAL
        )
        ''')
        
        cursor.execute('''
        CREATE TABLE IF NOT EXISTS request_metrics (
            timestamp DATETIME PRIMARY KEY,
            request_count INTEGER,
            avg_response_time REAL,
            error_count INTEGER,
            endpoint TEXT,
            user_agent TEXT
        )
        ''')
        
        cursor.execute('''
        CREATE TABLE IF NOT EXISTS model_metrics (
            timestamp DATETIME,
            model_name TEXT,
            inference_time REAL,
            memory_usage REAL,
            cache_hits INTEGER,
            cache_misses INTEGER,
            PRIMARY KEY (timestamp, model_name)
        )
        ''')
        
        cursor.execute('''
        CREATE TABLE IF NOT EXISTS alerts (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp DATETIME,
            alert_type TEXT,
            severity TEXT,
            message TEXT,
            resolved BOOLEAN DEFAULT 0,
            resolved_at DATETIME
        )
        ''')
        
        conn.commit()
        conn.close()
    
    def _monitoring_loop(self):
        """Main monitoring loop."""
        while self.monitoring_active:
            try:
                # Collect system metrics
                metrics = self.collect_system_metrics()
                
                # Store in memory
                timestamp = datetime.now()
                self.metrics_history['cpu'].append((timestamp, metrics['cpu']))
                self.metrics_history['memory'].append((timestamp, metrics['memory']))
                self.metrics_history['disk'].append((timestamp, metrics['disk']))
                self.metrics_history['network'].append((timestamp, metrics['network_sent']))
                
                if metrics['gpu_available']:
                    self.metrics_history['gpu'].append((timestamp, metrics['gpu_utilization']))
                
                # Store in database
                self.store_metrics(metrics)
                
                # Check for alerts
                self.check_alerts(metrics)
                
            except Exception as e:
                print(f"Monitoring error: {e}")
            
            time.sleep(5)  # Collect every 5 seconds
    
    def collect_system_metrics(self) -> dict:
        """Collect system metrics."""
        metrics = {
            'timestamp': datetime.now(),
            'cpu': psutil.cpu_percent(interval=1),
            'memory': psutil.virtual_memory().percent,
            'disk': psutil.disk_usage('/').percent,
            'network_sent': psutil.net_io_counters().bytes_sent,
            'network_recv': psutil.net_io_counters().bytes_recv,
            'gpu_available': False,
            'gpu_utilization': 0,
            'gpu_memory': 0
        }
        
        # Try to get GPU metrics
        try:
            gpus = GPUtil.getGPUs()
            if gpus:
                metrics['gpu_available'] = True
                metrics['gpu_utilization'] = gpus[0].load * 100
                metrics['gpu_memory'] = gpus[0].memoryUtil * 100
        except:
            pass
        
        return metrics
    
    def store_metrics(self, metrics: dict):
        """Store metrics in database."""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        cursor.execute('''
        INSERT INTO system_metrics 
        (timestamp, cpu_percent, memory_percent, disk_percent, 
         network_sent, network_recv, gpu_utilization, gpu_memory)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        ''', (
            metrics['timestamp'],
            metrics['cpu'],
            metrics['memory'],
            metrics['disk'],
            metrics['network_sent'],
            metrics['network_recv'],
            metrics['gpu_utilization'],
            metrics['gpu_memory']
        ))
        
        conn.commit()
        conn.close()
    
    def record_request(self, endpoint: str, response_time: float, 
                      user_agent: str = "", error: bool = False):
        """Record API request metrics."""
        self.total_requests += 1
        if error:
            self.total_errors += 1
        
        timestamp = datetime.now()
        
        # Store in memory
        self.metrics_history['requests'].append((timestamp, 1))
        self.metrics_history['response_time'].append((timestamp, response_time))
        if error:
            self.metrics_history['errors'].append((timestamp, 1))
        
        # Store in database
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        cursor.execute('''
        INSERT INTO request_metrics 
        (timestamp, request_count, avg_response_time, error_count, endpoint, user_agent)
        VALUES (?, ?, ?, ?, ?, ?)
        ''', (
            timestamp,
            1,
            response_time,
            1 if error else 0,
            endpoint,
            user_agent
        ))
        
        conn.commit()
        conn.close()
    
    def record_model_inference(self, model_name: str, inference_time: float,
                             memory_usage: float, cache_hit: bool):
        """Record model inference metrics."""
        timestamp = datetime.now()
        
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        cursor.execute('''
        INSERT INTO model_metrics 
        (timestamp, model_name, inference_time, memory_usage, cache_hits, cache_misses)
        VALUES (?, ?, ?, ?, ?, ?)
        ''', (
            timestamp,
            model_name,
            inference_time,
            memory_usage,
            1 if cache_hit else 0,
            0 if cache_hit else 1
        ))
        
        conn.commit()
        conn.close()
    
    def check_alerts(self, metrics: dict):
        """Check metrics against alert thresholds."""
        alerts = []
        
        # CPU alert
        if metrics['cpu'] > 90:
            alerts.append(('high_cpu', 'high', 
                         f"CPU usage at {metrics['cpu']:.1f}%"))
        
        # Memory alert
        if metrics['memory'] > 90:
            alerts.append(('high_memory', 'high',
                         f"Memory usage at {metrics['memory']:.1f}%"))
        
        # Disk alert
        if metrics['disk'] > 90:
            alerts.append(('high_disk', 'high',
                         f"Disk usage at {metrics['disk']:.1f}%"))
        
        # Error rate alert
        if self.total_requests > 100:
            error_rate = (self.total_errors / self.total_requests) * 100
            if error_rate > 5:
                alerts.append(('high_error_rate', 'critical',
                             f"Error rate at {error_rate:.1f}%"))
        
        # Store alerts
        for alert_type, severity, message in alerts:
            self.create_alert(alert_type, severity, message)
    
    def create_alert(self, alert_type: str, severity: str, message: str):
        """Create a new alert."""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        cursor.execute('''
        INSERT INTO alerts (timestamp, alert_type, severity, message)
        VALUES (?, ?, ?, ?)
        ''', (datetime.now(), alert_type, severity, message))
        
        conn.commit()
        conn.close()
    
    def get_recent_metrics(self, hours: int = 24) -> dict:
        """Get recent metrics from database."""
        conn = sqlite3.connect(self.db_path)
        
        # Get system metrics
        query = '''
        SELECT * FROM system_metrics 
        WHERE timestamp > datetime('now', ?)
        ORDER BY timestamp
        '''
        
        system_df = pd.read_sql_query(query, conn, params=(f'-{hours} hours',))
        
        # Get request metrics
        query = '''
        SELECT timestamp, 
               SUM(request_count) as total_requests,
               AVG(avg_response_time) as avg_response_time,
               SUM(error_count) as total_errors
        FROM request_metrics 
        WHERE timestamp > datetime('now', ?)
        GROUP BY strftime('%H', timestamp)
        ORDER BY timestamp
        '''
        
        request_df = pd.read_sql_query(query, conn, params=(f'-{hours} hours',))
        
        # Get model metrics
        query = '''
        SELECT model_name, 
               AVG(inference_time) as avg_inference_time,
               COUNT(*) as inference_count
        FROM model_metrics 
        WHERE timestamp > datetime('now', ?)
        GROUP BY model_name
        '''
        
        model_df = pd.read_sql_query(query, conn, params=(f'-{hours} hours',))
        
        # Get active alerts
        query = '''
        SELECT * FROM alerts 
        WHERE resolved = 0
        ORDER BY timestamp DESC
        LIMIT 10
        '''
        
        alerts_df = pd.read_sql_query(query, conn)
        
        conn.close()
        
        return {
            'system': system_df,
            'requests': request_df,
            'models': model_df,
            'alerts': alerts_df
        }
    
    def get_system_stats(self) -> dict:
        """Get current system statistics."""
        uptime = datetime.now() - self.start_time
        
        # Get from database
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        # Total requests
        cursor.execute('SELECT SUM(request_count) FROM request_metrics')
        total_requests = cursor.fetchone()[0] or 0
        
        # Total errors
        cursor.execute('SELECT SUM(error_count) FROM request_metrics')
        total_errors = cursor.fetchone()[0] or 0
        
        # Average response time
        cursor.execute('SELECT AVG(avg_response_time) FROM request_metrics')
        avg_response = cursor.fetchone()[0] or 0
        
        conn.close()
        
        return {
            'uptime': str(uptime).split('.')[0],
            'total_requests': total_requests,
            'total_errors': total_errors,
            'error_rate': (total_errors / total_requests * 100) if total_requests > 0 else 0,
            'avg_response_time': avg_response,
            'start_time': self.start_time
        }

class MonitoringDashboard:
    """Streamlit monitoring dashboard."""
    
    def __init__(self):
        self.monitor = SystemMonitor()
        self.setup_page()
    
    def setup_page(self):
        """Setup Streamlit page configuration."""
        st.set_page_config(
            page_title="System Monitoring Dashboard",
            page_icon="📊",
            layout="wide",
            initial_sidebar_state="expanded"
        )
        
        # Custom CSS
        st.markdown("""
        <style>
            .metric-card {
                background-color: #f0f2f6;
                padding: 1rem;
                border-radius: 0.5rem;
                margin-bottom: 1rem;
            }
            .alert-critical {
                background-color: #fecaca;
                padding: 1rem;
                border-radius: 0.5rem;
                margin: 0.5rem 0;
            }
            .alert-high {
                background-color: #fde68a;
                padding: 1rem;
                border-radius: 0.5rem;
                margin: 0.5rem 0;
            }
            .alert-medium {
                background-color: #bfdbfe;
                padding: 1rem;
                border-radius: 0.5rem;
                margin: 0.5rem 0;
            }
        </style>
        """, unsafe_allow_html=True)
    
    def run(self):
        """Run the dashboard."""
        st.title("📊 System Monitoring Dashboard")
        
        # Auto-refresh
        auto_refresh = st.sidebar.checkbox("Auto-refresh", value=True)
        refresh_interval = st.sidebar.slider("Refresh interval (seconds)", 5, 60, 10)
        
        if auto_refresh:
            time.sleep(refresh_interval)
            st.rerun()
        
        # Time range selector
        time_range = st.sidebar.selectbox(
            "Time Range",
            ["Last Hour", "Last 6 Hours", "Last 24 Hours", "Last Week"],
            index=2
        )
        
        time_map = {
            "Last Hour": 1,
            "Last 6 Hours": 6,
            "Last 24 Hours": 24,
            "Last Week": 168
        }
        
        hours = time_map[time_range]
        
        # Load metrics
        metrics = self.monitor.get_recent_metrics(hours)
        stats = self.monitor.get_system_stats()
        
        # Display main metrics
        self.display_overview_metrics(stats)
        
        # Create tabs
        tab1, tab2, tab3, tab4, tab5 = st.tabs([
            "📈 System Metrics", "🌐 API Metrics", "🤖 Model Metrics", 
            "🚨 Alerts", "📊 Reports"
        ])
        
        with tab1:
            self.display_system_metrics(metrics['system'])
        
        with tab2:
            self.display_api_metrics(metrics['requests'])
        
        with tab3:
            self.display_model_metrics(metrics['models'])
        
        with tab4:
            self.display_alerts(metrics['alerts'])
        
        with tab5:
            self.display_reports(metrics)
    
    def display_overview_metrics(self, stats: dict):
        """Display overview metrics."""
        col1, col2, col3, col4, col5 = st.columns(5)
        
        with col1:
            st.metric("Uptime", stats['uptime'])
        
        with col2:
            st.metric("Total Requests", f"{stats['total_requests']:,}")
        
        with col3:
            st.metric("Error Rate", f"{stats['error_rate']:.1f}%")
        
        with col4:
            st.metric("Avg Response Time", f"{stats['avg_response_time']:.1f}ms")
        
        with col5:
            # Current CPU usage
            cpu = psutil.cpu_percent()
            st.metric("Current CPU", f"{cpu:.1f}%")
        
        # Progress bars for resources
        col1, col2, col3 = st.columns(3)
        
        with col1:
            memory = psutil.virtual_memory()
            st.progress(memory.percent / 100, text=f"Memory: {memory.percent}%")
        
        with col2:
            disk = psutil.disk_usage('/')
            st.progress(disk.percent / 100, text=f"Disk: {disk.percent}%")
        
        with col3:
            # Network I/O
            net_io = psutil.net_io_counters()
            sent_mb = net_io.bytes_sent / (1024 * 1024)
            recv_mb = net_io.bytes_recv / (1024 * 1024)
            st.metric("Network", f"↑{sent_mb:.1f}MB ↓{recv_mb:.1f}MB")
    
    def display_system_metrics(self, system_df: pd.DataFrame):
        """Display system metrics charts."""
        if system_df.empty:
            st.info("No system metrics data available.")
            return
        
        # Convert timestamp
        system_df['timestamp'] = pd.to_datetime(system_df['timestamp'])
        
        # Create subplots
        fig = make_subplots(
            rows=2, cols=2,
            subplot_titles=('CPU Usage', 'Memory Usage', 'Disk Usage', 'GPU Usage'),
            vertical_spacing=0.15
        )
        
        # CPU Usage
        fig.add_trace(
            go.Scatter(x=system_df['timestamp'], y=system_df['cpu_percent'],
                      mode='lines', name='CPU', line=dict(color='blue')),
            row=1, col=1
        )
        
        # Memory Usage
        fig.add_trace(
            go.Scatter(x=system_df['timestamp'], y=system_df['memory_percent'],
                      mode='lines', name='Memory', line=dict(color='green')),
            row=1, col=2
        )
        
        # Disk Usage
        fig.add_trace(
            go.Scatter(x=system_df['timestamp'], y=system_df['disk_percent'],
                      mode='lines', name='Disk', line=dict(color='orange')),
            row=2, col=1
        )
        
        # GPU Usage (if available)
        if 'gpu_utilization' in system_df.columns:
            fig.add_trace(
                go.Scatter(x=system_df['timestamp'], y=system_df['gpu_utilization'],
                          mode='lines', name='GPU', line=dict(color='red')),
                row=2, col=2
            )
        
        fig.update_layout(height=600, showlegend=False)
        st.plotly_chart(fig, use_container_width=True)
        
        # Show statistics
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            st.metric("Avg CPU", f"{system_df['cpu_percent'].mean():.1f}%")
        
        with col2:
            st.metric("Avg Memory", f"{system_df['memory_percent'].mean():.1f}%")
        
        with col3:
            st.metric("Avg Disk", f"{system_df['disk_percent'].mean():.1f}%")
        
        with col4:
            if 'gpu_utilization' in system_df.columns:
                st.metric("Avg GPU", f"{system_df['gpu_utilization'].mean():.1f}%")
    
    def display_api_metrics(self, request_df: pd.DataFrame):
        """Display API metrics charts."""
        if request_df.empty:
            st.info("No API metrics data available.")
            return
        
        # Convert timestamp
        request_df['timestamp'] = pd.to_datetime(request_df['timestamp'])
        
        # Create subplots
        fig = make_subplots(
            rows=2, cols=2,
            subplot_titles=('Request Rate', 'Response Time', 'Error Rate', 'Requests by Hour'),
            vertical_spacing=0.15
        )
        
        # Request Rate
        fig.add_trace(
            go.Bar(x=request_df['timestamp'], y=request_df['total_requests'],
                   name='Requests', marker_color='blue'),
            row=1, col=1
        )
        
        # Response Time
        fig.add_trace(
            go.Scatter(x=request_df['timestamp'], y=request_df['avg_response_time'],
                      mode='lines+markers', name='Response Time', line=dict(color='green')),
            row=1, col=2
        )
        
        # Error Rate
        if 'total_errors' in request_df.columns:
            error_rate = (request_df['total_errors'] / request_df['total_requests']) * 100
            fig.add_trace(
                go.Scatter(x=request_df['timestamp'], y=error_rate,
                          mode='lines', name='Error Rate', line=dict(color='red')),
                row=2, col=1
            )
        
        # Requests by Hour (histogram)
        if not request_df.empty:
            request_df['hour'] = request_df['timestamp'].dt.hour
            hourly_counts = request_df.groupby('hour')['total_requests'].sum().reset_index()
            
            fig.add_trace(
                go.Bar(x=hourly_counts['hour'], y=hourly_counts['total_requests'],
                       name='Hourly Distribution', marker_color='purple'),
                row=2, col=2
            )
        
        fig.update_layout(height=600, showlegend=False)
        st.plotly_chart(fig, use_container_width=True)
        
        # Show endpoint statistics
        st.subheader("Endpoint Statistics")
        
        # Get endpoint data from database
        conn = sqlite3.connect(self.monitor.db_path)
        query = '''
        SELECT endpoint, 
               SUM(request_count) as total_requests,
               AVG(avg_response_time) as avg_response_time,
               SUM(error_count) as total_errors
        FROM request_metrics 
        GROUP BY endpoint
        ORDER BY total_requests DESC
        LIMIT 10
        '''
        
        endpoint_df = pd.read_sql_query(query, conn)
        conn.close()
        
        if not endpoint_df.empty:
            st.dataframe(endpoint_df, use_container_width=True)
    
    def display_model_metrics(self, model_df: pd.DataFrame):
        """Display model metrics."""
        if model_df.empty:
            st.info("No model metrics data available.")
            return
        
        st.subheader("Model Performance")
        
        # Create bar charts
        col1, col2 = st.columns(2)
        
        with col1:
            fig = px.bar(model_df, x='model_name', y='avg_inference_time',
                        title='Average Inference Time by Model',
                        color='avg_inference_time',
                        color_continuous_scale='Viridis')
            st.plotly_chart(fig, use_container_width=True)
        
        with col2:
            fig = px.bar(model_df, x='model_name', y='inference_count',
                        title='Inference Count by Model',
                        color='inference_count',
                        color_continuous_scale='Plasma')
            st.plotly_chart(fig, use_container_width=True)
        
        # Detailed metrics
        st.subheader("Detailed Model Metrics")
        st.dataframe(model_df, use_container_width=True)
        
        # Cache statistics
        st.subheader("Cache Performance")
        
        conn = sqlite3.connect(self.monitor.db_path)
        query = '''
        SELECT 
            SUM(cache_hits) as total_hits,
            SUM(cache_misses) as total_misses,
            (SUM(cache_hits) * 1.0 / (SUM(cache_hits) + SUM(cache_misses))) * 100 as hit_rate
        FROM model_metrics
        '''
        
        cache_df = pd.read_sql_query(query, conn)
        conn.close()
        
        if not cache_df.empty:
            col1, col2, col3 = st.columns(3)
            
            with col1:
                st.metric("Cache Hits", f"{cache_df.iloc[0]['total_hits']:,}")
            
            with col2:
                st.metric("Cache Misses", f"{cache_df.iloc[0]['total_misses']:,}")
            
            with col3:
                hit_rate = cache_df.iloc[0]['hit_rate']
                st.metric("Hit Rate", f"{hit_rate:.1f}%")
                st.progress(hit_rate / 100)
    
    def display_alerts(self, alerts_df: pd.DataFrame):
        """Display active alerts."""
        st.subheader("🚨 Active Alerts")
        
        if alerts_df.empty:
            st.success("No active alerts!")
            return
        
        # Display alerts by severity
        for _, alert in alerts_df.iterrows():
            severity = alert['severity']
            message = alert['message']
            timestamp = pd.to_datetime(alert['timestamp'])
            
            if severity == 'critical':
                st.markdown(f"""
                <div class="alert-critical">
                    <strong>🚨 CRITICAL</strong> - {timestamp.strftime('%Y-%m-%d %H:%M:%S')}<br/>
                    {message}
                </div>
                """, unsafe_allow_html=True)
            
            elif severity == 'high':
                st.markdown(f"""
                <div class="alert-high">
                    <strong>⚠️ HIGH</strong> - {timestamp.strftime('%Y-%m-%d %H:%M:%S')}<br/>
                    {message}
                </div>
                """, unsafe_allow_html=True)
            
            else:
                st.markdown(f"""
                <div class="alert-medium">
                    <strong>ℹ️ MEDIUM</strong> - {timestamp.strftime('%Y-%m-%d %H:%M:%S')}<br/>
                    {message}
                </div>
                """, unsafe_allow_html=True)
        
        # Alert statistics
        st.subheader("Alert Statistics")
        
        severity_counts = alerts_df['severity'].value_counts()
        
        col1, col2, col3 = st.columns(3)
        
        with col1:
            critical_count = severity_counts.get('critical', 0)
            st.metric("Critical Alerts", critical_count)
        
        with col2:
            high_count = severity_counts.get('high', 0)
            st.metric("High Alerts", high_count)
        
        with col3:
            medium_count = severity_counts.get('medium', 0)
            st.metric("Medium Alerts", medium_count)
        
        # Resolution controls
        st.subheader("Alert Management")
        
        if st.button("Acknowledge All Alerts"):
            conn = sqlite3.connect(self.monitor.db_path)
            cursor = conn.cursor()
            
            cursor.execute('''
            UPDATE alerts SET resolved = 1, resolved_at = datetime('now')
            WHERE resolved = 0
            ''')
            
            conn.commit()
            conn.close()
            
            st.success("All alerts acknowledged!")
            st.rerun()
    
    def display_reports(self, metrics: dict):
        """Generate and display reports."""
        st.subheader("📊 System Reports")
        
        # Time period selector for reports
        report_period = st.selectbox(
            "Report Period",
            ["Today", "Yesterday", "Last 7 Days", "Last 30 Days", "Custom"]
        )
        
        # Generate report
        if st.button("Generate Report"):
            with st.spinner("Generating report..."):
                report = self.generate_report(metrics, report_period)
                
                # Display report
                st.json(report)
                
                # Download button
                report_json = json.dumps(report, indent=2, default=str)
                
                st.download_button(
                    label="Download Report (JSON)",
                    data=report_json,
                    file_name=f"system_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json",
                    mime="application/json"
                )
        
        # Performance insights
        st.subheader("Performance Insights")
        
        insights = self.generate_insights(metrics)
        
        for insight in insights:
            with st.expander(insight['title']):
                st.write(insight['description'])
                
                if 'recommendation' in insight:
                    st.info(f"**Recommendation**: {insight['recommendation']}")
                
                if 'data' in insight:
                    st.dataframe(insight['data'])
    
    def generate_report(self, metrics: dict, period: str) -> dict:
        """Generate system report."""
        stats = self.monitor.get_system_stats()
        
        report = {
            'generated_at': datetime.now().isoformat(),
            'period': period,
            'system_stats': stats,
            'summary': {
                'total_requests': stats['total_requests'],
                'total_errors': stats['total_errors'],
                'error_rate': stats['error_rate'],
                'uptime': stats['uptime']
            },
            'metrics': {}
        }
        
        # Add metric summaries
        for metric_name, metric_df in metrics.items():
            if not metric_df.empty:
                numeric_cols = metric_df.select_dtypes(include=[np.number]).columns
                report['metrics'][metric_name] = {
                    'summary': metric_df[numeric_cols].describe().to_dict(),
                    'sample_size': len(metric_df)
                }
        
        return report
    
    def generate_insights(self, metrics: dict) -> List[dict]:
        """Generate performance insights."""
        insights = []
        
        # Check for high error rates
        if not metrics['requests'].empty:
            error_rate = (metrics['requests']['total_errors'].sum() / 
                         metrics['requests']['total_requests'].sum()) * 100
            
            if error_rate > 5:
                insights.append({
                    'title': '⚠️ High Error Rate Detected',
                    'description': f'The system error rate is {error_rate:.1f}%, which exceeds the 5% threshold.',
                    'recommendation': 'Investigate recent API errors and check system logs for issues.',
                    'severity': 'high'
                })
        
        # Check for slow response times
        if not metrics['requests'].empty:
            avg_response = metrics['requests']['avg_response_time'].mean()
            
            if avg_response > 1000:  # More than 1 second
                insights.append({
                    'title': '🐌 Slow Response Times',
                    'description': f'Average response time is {avg_response:.1f}ms, which may impact user experience.',
                    'recommendation': 'Consider optimizing database queries, adding caching, or scaling resources.',
                    'severity': 'medium'
                })
        
        # Check for resource constraints
        if not metrics['system'].empty:
            avg_cpu = metrics['system']['cpu_percent'].mean()
            avg_memory = metrics['system']['memory_percent'].mean()
            
            if avg_cpu > 80:
                insights.append({
                    'title': '🔥 High CPU Utilization',
                    'description': f'Average CPU utilization is {avg_cpu:.1f}%, indicating potential resource constraints.',
                    'recommendation': 'Consider scaling CPU resources or optimizing resource-intensive processes.',
                    'severity': 'high'
                })
            
            if avg_memory > 85:
                insights.append({
                    'title': '💾 High Memory Usage',
                    'description': f'Average memory usage is {avg_memory:.1f}%, approaching capacity limits.',
                    'recommendation': 'Consider increasing memory allocation or optimizing memory usage in applications.',
                    'severity': 'high'
                })
        
        # Check for uneven request distribution
        if not metrics['requests'].empty and len(metrics['requests']) > 1:
            request_std = metrics['requests']['total_requests'].std()
            request_mean = metrics['requests']['total_requests'].mean()
            
            if request_std > request_mean:  # Highly variable
                insights.append({
                    'title': '📈 Uneven Request Distribution',
                    'description': 'Request volume shows high variability, which may indicate bursty traffic patterns.',
                    'recommendation': 'Consider implementing rate limiting or auto-scaling to handle traffic spikes.',
                    'severity': 'medium'
                })
        
        return insights

# Run the dashboard
if __name__ == "__main__":
    dashboard = MonitoringDashboard()
    dashboard.run()