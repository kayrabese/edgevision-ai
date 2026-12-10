import 'dart:convert';
import 'package:flutter/material.dart';
import 'package:http/http.dart' as http;

void main() {
  runApp(const EdgeVisionApp());
}

class EdgeVisionApp extends StatelessWidget {
  const EdgeVisionApp({super.key});

  @override
  Widget build(BuildContext context) {
    return MaterialApp(
      title: 'EdgeVision AI Monitor',
      debugShowCheckedModeBanner: false,
      theme: ThemeData(
        colorScheme: ColorScheme.fromSeed(
          seedColor: const Color(0xFF0F172A),
          brightness: Brightness.dark,
        ),
        useMaterial3: true,
      ),
      home: const SafetyDashboardPage(),
    );
  }
}

class SafetyEventItem {
  final String eventType;
  final String severity;
  final String zoneName;
  final String details;
  final String timestamp;

  SafetyEventItem({
    required this.eventType,
    required this.severity,
    required this.zoneName,
    required this.details,
    required this.timestamp,
  });

  factory SafetyEventItem.fromJson(Map<String, dynamic> json) {
    return SafetyEventItem(
      eventType: json['event_type'] ?? 'UNKNOWN',
      severity: json['severity'] ?? 'LOW',
      zoneName: json['zone_name'] ?? 'N/A',
      details: json['details'] ?? '',
      timestamp: json['timestamp'] ?? '',
    );
  }
}

class SafetyDashboardPage extends StatefulWidget {
  const SafetyDashboardPage({super.key});

  @override
  State<SafetyDashboardPage> createState() => _SafetyDashboardPageState();
}

class _SafetyDashboardPageState extends State<SafetyDashboardPage> {
  // Emulator icin 10.0.2.2, yerel test icin localhost kullanilabilir
  static const String apiBaseUrl = 'http://10.0.2.2:8000';

  bool isLoading = true;
  bool usingDemoData = false;
  int totalEvents = 0;
  int criticalEvents = 0;
  double avgInferenceMs = 0.0;
  List<SafetyEventItem> events = [];

  @override
  void initState() {
    super.initState();
    fetchDashboardData();
  }

  Future<void> fetchDashboardData() async {
    setState(() => isLoading = true);

    try {
      final summaryResp = await http
          .get(Uri.parse('$apiBaseUrl/api/v1/summary'))
          .timeout(const Duration(seconds: 4));
      final eventsResp = await http
          .get(Uri.parse('$apiBaseUrl/api/v1/events?limit=15'))
          .timeout(const Duration(seconds: 4));

      if (summaryResp.statusCode == 200 && eventsResp.statusCode == 200) {
        final summaryJson = jsonDecode(summaryResp.body) as Map<String, dynamic>;
        final eventsJson = jsonDecode(eventsResp.body) as Map<String, dynamic>;
        final rawList = (eventsJson['events'] as List<dynamic>? ?? []);

        setState(() {
          totalEvents = summaryJson['total_events'] ?? 0;
          criticalEvents = summaryJson['critical_events'] ?? 0;
          avgInferenceMs = (summaryJson['avg_inference_ms'] ?? 0).toDouble();
          events = rawList
              .map((e) => SafetyEventItem.fromJson(e as Map<String, dynamic>))
              .toList();
          usingDemoData = false;
          isLoading = false;
        });
        return;
      }
    } catch (_) {
      // Backend erisilemezse demo verisine dus
    }

    setState(() {
      usingDemoData = true;
      totalEvents = 4;
      criticalEvents = 3;
      avgInferenceMs = 18.7;
      events = [
        SafetyEventItem(
          eventType: 'ZONE_INTRUSION',
          severity: 'CRITICAL',
          zoneName: 'LOADING_DOCK_A',
          details: 'Yaya yasakli bolgeye girdi (LOADING_DOCK_A), guven=0.92',
          timestamp: 'Canli Demo',
        ),
        SafetyEventItem(
          eventType: 'NEAR_MISS',
          severity: 'CRITICAL',
          zoneName: 'MAIN_AISLE',
          details: 'Forklift-Yaya yakin temas riski: 42.5px',
          timestamp: 'Canli Demo',
        ),
        SafetyEventItem(
          eventType: 'NEAR_MISS',
          severity: 'MEDIUM',
          zoneName: 'MAIN_AISLE',
          details: 'Forklift-Yaya yakin temas riski: 98.0px',
          timestamp: 'Canli Demo',
        ),
      ];
      isLoading = false;
    });
  }

  Color _severityColor(String severity) {
    switch (severity) {
      case 'CRITICAL':
        return Colors.redAccent;
      case 'MEDIUM':
        return Colors.orangeAccent;
      default:
        return Colors.greenAccent;
    }
  }

  @override
  Widget build(BuildContext context) {
    return Scaffold(
      appBar: AppBar(
        title: const Text('EdgeVision AI — Saha Izleme'),
        actions: [
          IconButton(
            icon: const Icon(Icons.refresh),
            onPressed: fetchDashboardData,
            tooltip: 'Verileri Yenile',
          ),
        ],
      ),
      body: isLoading
          ? const Center(child: CircularProgressIndicator())
          : Padding(
              padding: const EdgeInsets.all(16.0),
              child: Column(
                crossAxisAlignment: CrossAxisAlignment.start,
                children: [
                  if (usingDemoData)
                    Container(
                      width: double.infinity,
                      margin: const EdgeInsets.only(bottom: 12),
                      padding: const EdgeInsets.all(10),
                      decoration: BoxDecoration(
                        color: Colors.amber.withOpacity(0.15),
                        borderRadius: BorderRadius.circular(8),
                        border: Border.all(color: Colors.amberAccent),
                      ),
                      child: const Text(
                        'Demo Modu: FastAPI sunucusuna erisilemedigi icin ornek veriler gosteriliyor.',
                        style: TextStyle(fontSize: 12),
                      ),
                    ),
                  Row(
                    children: [
                      _MetricCard(
                        title: 'Toplam Olay',
                        value: '$totalEvents',
                        color: Colors.lightBlueAccent,
                      ),
                      const SizedBox(width: 10),
                      _MetricCard(
                        title: 'Kritik',
                        value: '$criticalEvents',
                        color: Colors.redAccent,
                      ),
                      const SizedBox(width: 10),
                      _MetricCard(
                        title: 'Gecikme',
                        value: '${avgInferenceMs.toStringAsFixed(1)} ms',
                        color: Colors.tealAccent,
                      ),
                    ],
                  ),
                  const SizedBox(height: 20),
                  const Text(
                    'Son Guvenlik Olaylari',
                    style: TextStyle(fontSize: 18, fontWeight: FontWeight.bold),
                  ),
                  const SizedBox(height: 10),
                  Expanded(
                    child: ListView.separated(
                      itemCount: events.length,
                      separatorBuilder: (_, __) => const SizedBox(height: 8),
                      itemBuilder: (context, index) {
                        final item = events[index];
                        final color = _severityColor(item.severity);
                        return Card(
                          child: ListTile(
                            leading: CircleAvatar(
                              backgroundColor: color.withOpacity(0.2),
                              child: Icon(Icons.warning_amber_rounded, color: color),
                            ),
                            title: Text('${item.eventType} • ${item.zoneName}'),
                            subtitle: Text(item.details),
                            trailing: Chip(
                              label: Text(
                                item.severity,
                                style: const TextStyle(fontSize: 11, fontWeight: FontWeight.bold),
                              ),
                              backgroundColor: color.withOpacity(0.25),
                            ),
                          ),
                        );
                      },
                    ),
                  ),
                ],
              ),
            ),
    );
  }
}

class _MetricCard extends StatelessWidget {
  final String title;
  final String value;
  final Color color;

  const _MetricCard({
    required this.title,
    required this.value,
    required this.color,
  });

  @override
  Widget build(BuildContext context) {
    return Expanded(
      child: Container(
        padding: const EdgeInsets.all(14),
        decoration: BoxDecoration(
          color: color.withOpacity(0.12),
          borderRadius: BorderRadius.circular(12),
          border: Border.all(color: color.withOpacity(0.5)),
        ),
        child: Column(
          crossAxisAlignment: CrossAxisAlignment.start,
          children: [
            Text(title, style: const TextStyle(fontSize: 12, color: Colors.white70)),
            const SizedBox(height: 6),
            Text(
              value,
              style: TextStyle(fontSize: 20, fontWeight: FontWeight.bold, color: color),
            ),
          ],
        ),
      ),
    );
  }
}
