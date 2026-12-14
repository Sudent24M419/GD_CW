Список приведенных файлов:
•	functions_2.py — актуальное расчётное ядро с исправленным согласованием перемещения поршня и сетки. Запуск не требуется
•	test_1_errors_relative.py — строит рисунок П.3 и возвращает данные для таблицы П.2.3
•	test_2_&_3_errors_relative.py ¬¬¬¬— строит рисунок П.2 и данные для таблиц П.2.4 и П.2.5.
•	test_fig3_&_fig4.py — строит рисунки 3 и 4 (x-t диаграмму).
•	GIF_script.py — строит GIF после test_fig3_&_fig4.py. (Построение вспомогательное, напрямую в работе не используется и не упоминается, является более наглядным аналогом x-t диаграммы)
•	sigma_saturation_sweep_to_100.py — строит зависимость насыщения скорости при увеличении давления (рисунок 5)

•	CMA-ES_test_Z_20.py — оптимизирует сплайн из 20 узлов, возвращает данные оптимального профиля для таблицы П.3.1
•	M20_visual_updated.py — строит рисунок 6 после CMA-ES_test_Z_20.py.
•	th_sigma_sweep_final.py — выполняет перебор и оптимизацию на каждом шаге th-профиля и ступени при σmax = 2–15. Строит рисунки 7 и 8.
•	Fit_emp.py — строит аппроксимации δ и ξс после th_sigma_sweep_final.py. (Рисунки 9-10). Запускается в папке с результатами теста th_sigma_sweep_final.py
•	tanh_delta_grid_refinement_sigma10.py — проверяет сеточную зависимость δ при σmax = 10. (Рисунок 11)
•	final_comparison_grid_convergence.py — выполняет итоговое сравнение и сеточную проверку. Рисунки 12-13
•	test_energy.py — Рисунок П.1
•	Порядок запуска: test_fig3_&_fig4.py → GIF_script.py (опционально); CMA-ES_test_Z_20.py → Z20_visual.py → final_comparison_grid_convergence.py; th_sigma_sweep_final.py → Fit_emp.py → final_comparison_grid_convergence.py. Остальные тесты запускаются независимо
