source ./src.sh

result="$(add 2 3)"
if [ "$result" = 5 ]; then
    echo PASS
else
    echo "FAIL: add 2 3 printed $result, expected 5"
    false
fi
